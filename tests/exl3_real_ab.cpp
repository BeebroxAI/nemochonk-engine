#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "exl3.hpp"
#include "full_tensor_io.h"

namespace engine_baseline { void exl3_matvec(const engine::Exl3View&, const float*, float*, hipStream_t); }
struct Case { const char* name; int device; const char* prefix; int rows, cols; };
static double median(std::vector<double> v) { std::sort(v.begin(),v.end()); return v[v.size()/2]; }
static void times(std::ofstream& out,const char* name,const std::vector<double>& values) {
    out << "\"" << name << "\":[";
    for(size_t i=0;i<values.size();++i) out << (i?",":"") << values[i];
    out << "]";
}
int main(int argc,char**argv) {
    if(argc<3||argc>5) { std::cerr<<"usage: exl3_real_ab MANIFEST CKPT_DIR [OUTPUT.jsonl] [NAME_SUBSTRING]\n"; return 2; }
    const Case cases[] = {
        {"expert_w1_r9700_0",0,"layers.21.experts.365.w1",1536,7168},
        {"expert_w2_r9700_0",0,"layers.21.experts.365.w2",7168,1536},
        {"expert_w1_r9700_1",1,"layers.12.experts.0.w1",1536,7168},
        {"expert_w2_r9700_1",1,"layers.12.experts.0.w2",7168,1536},
        {"expert_w1_halo",2,"layers.33.experts.226.w1",1536,7168},
        {"expert_w2_halo",2,"layers.33.experts.226.w2",7168,1536},
        {"gdp_wq",0,"layers.0.attention.wq",5632,5120},
        {"dsa_wq",0,"layers.5.attention.wq",5632,8192},
        {"routed_down",0,"layers.5.routed_expert_down_proj",5632,1536},
        {"routed_up",0,"layers.5.routed_expert_up_proj",1536,5632},
        {"dense_w1",0,"layers.1.ffn.ffn.w1",5632,22528},
        {"head",0,"output",5632,262144},
    };
    constexpr int kRounds = 12;
    bool pass=true;
    try {
        FullCheckpoint source(argv[1],argv[2]);
        std::ofstream file;
        if(argc>=4){file.open(argv[3]);if(!file)throw std::runtime_error("cannot open output");}
        const std::string filter=argc>=5?argv[4]:"";
        for(const auto&c:cases){
            if(!filter.empty()&&filter!=c.name)continue;
            HIP_CHECK(hipSetDevice(c.device));FullDevice device(c.device);
            std::string prefix=std::string(c.prefix)+".";
            for(const char*suffix:{"trellis","suh","svh"})device.load(source,prefix+suffix);
            float *x,*base,*cand;HIP_CHECK(hipMalloc(&x,c.rows*sizeof(float)));HIP_CHECK(hipMalloc(&base,c.cols*sizeof(float)));HIP_CHECK(hipMalloc(&cand,c.cols*sizeof(float)));
            std::vector<float>input(c.rows),expected(c.cols),actual(c.cols);
            for(int i=0;i<c.rows;++i)input[i]=0.01f*std::sin(0.1f*i);
            HIP_CHECK(hipMemcpy(x,input.data(),input.size()*sizeof(float),hipMemcpyHostToDevice));
            int k2=int(16*device.weight_sizes.at(prefix+"trellis")/(size_t(c.rows)*c.cols));
            engine::Exl3View view{static_cast<const uint16_t*>(device.weight(prefix+"trellis")),static_cast<const uint16_t*>(device.weight(prefix+"suh")),static_cast<const uint16_t*>(device.weight(prefix+"svh")),c.rows,c.cols,k2};
            for(int warm=0;warm<12;++warm){engine_baseline::exl3_matvec(view,x,base,device.compute);engine::exl3_matvec(view,x,cand,device.compute);}
            engine_baseline::exl3_matvec(view,x,base,device.compute);engine::exl3_matvec(view,x,cand,device.compute);
            HIP_CHECK(hipMemcpy(expected.data(),base,expected.size()*sizeof(float),hipMemcpyDeviceToHost));HIP_CHECK(hipMemcpy(actual.data(),cand,actual.size()*sizeof(float),hipMemcpyDeviceToHost));
            float max_abs=0,max_scaled=0;bool finite=true;
            for(int i=0;i<c.cols;++i){float d=std::abs(expected[i]-actual[i]);max_abs=std::max(max_abs,d);max_scaled=std::max(max_scaled,d/std::max(1e-3f,std::abs(expected[i])));finite&=std::isfinite(actual[i]);}
            hipEvent_t begin,end;HIP_CHECK(hipEventCreate(&begin));HIP_CHECK(hipEventCreate(&end));
            std::vector<double>base_ms,cand_ms;
            for(int r=0;r<kRounds;++r){
                bool base_first=r%2==0;
                for(int arm=0;arm<2;++arm){bool is_base=(arm==0)==base_first;
                    HIP_CHECK(hipEventRecord(begin,device.compute));
                    if(is_base)engine_baseline::exl3_matvec(view,x,base,device.compute);else engine::exl3_matvec(view,x,cand,device.compute);
                    HIP_CHECK(hipEventRecord(end,device.compute));HIP_CHECK(hipStreamSynchronize(device.compute));
                    float ms;HIP_CHECK(hipEventElapsedTime(&ms,begin,end));(is_base?base_ms:cand_ms).push_back(ms);
                }
            }
            double bm=median(base_ms),cm=median(cand_ms),bytes=device.weight_sizes.at(prefix+"trellis")+device.weight_sizes.at(prefix+"suh")+device.weight_sizes.at(prefix+"svh");
            bool case_pass=finite&&max_scaled<0.02;pass&=case_pass;
            std::ofstream&out=file;std::ostream&console=std::cout;
            auto write=[&](std::ostream&o){o<<std::setprecision(10)<<"{\"name\":\""<<c.name<<"\",\"device\":"<<c.device<<",\"rows\":"<<c.rows<<",\"cols\":"<<c.cols<<",\"k2\":"<<k2<<",\"rounds\":"<<kRounds<<",\"finite\":"<<(finite?"true":"false")<<",\"max_abs\":"<<max_abs<<",\"max_scaled\":"<<max_scaled<<",\"pass\":"<<(case_pass?"true":"false")<<",\"baseline_ms\":"<<bm<<",\"candidate_ms\":"<<cm<<",\"speedup\":"<<bm/cm<<",\"baseline_GBps\":"<<bytes/(bm*1e6)<<",\"candidate_GBps\":"<<bytes/(cm*1e6)<<",\"baseline_times_ms\":[";for(size_t i=0;i<base_ms.size();++i)o<<(i?",":"")<<base_ms[i];o<<"],\"candidate_times_ms\":[";for(size_t i=0;i<cand_ms.size();++i)o<<(i?",":"")<<cand_ms[i];o<<"]}";};
            write(console);console<<"\n";if(file.is_open()){write(file);file<<"\n";file.flush();}
            HIP_CHECK(hipEventDestroy(begin));HIP_CHECK(hipEventDestroy(end));HIP_CHECK(hipFree(x));HIP_CHECK(hipFree(base));HIP_CHECK(hipFree(cand));
        }
    }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 2;}
    return pass?0:1;
}
