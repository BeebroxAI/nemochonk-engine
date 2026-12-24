#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "exl3.hpp"

namespace engine_baseline { void exl3_matvec(const engine::Exl3View&, const float*, float*, hipStream_t); }
#define HIP_CHECK(x) do { hipError_t e=(x); if(e!=hipSuccess) throw std::runtime_error(std::string(#x)+": "+hipGetErrorString(e)); } while(0)
static double median(std::vector<double> v) { std::sort(v.begin(),v.end()); return v[v.size()/2]; }
static void print_times(const char* name,const std::vector<double>& v) {
    std::cout << "\"" << name << "\":[";
    for(size_t i=0;i<v.size();++i) std::cout << (i?",":"") << v[i];
    std::cout << "]";
}
int main(int argc,char**argv) {
    if(argc<6||argc>7) { std::cerr<<"usage: exl3_ab_bench K N K2 DEVICE ROUNDS [SEED]\n"; return 2; }
    try {
        const int K=std::stoi(argv[1]),N=std::stoi(argv[2]),K2=std::stoi(argv[3]),device=std::stoi(argv[4]),rounds=std::stoi(argv[5]);
        const uint32_t seed=argc==7?uint32_t(std::stoul(argv[6])):19;
        if(K%128||N%128||K2<1||K2>16||rounds<1) throw std::runtime_error("invalid shape or rounds");
        HIP_CHECK(hipSetDevice(device));
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.5f,0.5f);
        std::vector<float>x(K),actual(N),expected(N);
        for(float&v:x)v=dist(rng);
        std::vector<uint16_t>suh(K),svh(N),trellis(size_t(K)*N*K2/32);
        for(uint16_t&v:suh)v=__half_as_ushort(__float2half_rn(0.75f+0.5f*dist(rng)));
        for(uint16_t&v:svh)v=__half_as_ushort(__float2half_rn(0.75f+0.5f*dist(rng)));
        for(uint16_t&v:trellis)v=uint16_t(rng());
        float *dx,*base,*cand;uint16_t *dsuh,*dsvh,*dt;
        HIP_CHECK(hipMalloc(&dx,K*sizeof(float)));HIP_CHECK(hipMalloc(&base,N*sizeof(float)));HIP_CHECK(hipMalloc(&cand,N*sizeof(float)));
        HIP_CHECK(hipMalloc(&dsuh,K*sizeof(uint16_t)));HIP_CHECK(hipMalloc(&dsvh,N*sizeof(uint16_t)));HIP_CHECK(hipMalloc(&dt,trellis.size()*sizeof(uint16_t)));
        HIP_CHECK(hipMemcpy(dx,x.data(),K*sizeof(float),hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsuh,suh.data(),K*sizeof(uint16_t),hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dsvh,svh.data(),N*sizeof(uint16_t),hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dt,trellis.data(),trellis.size()*sizeof(uint16_t),hipMemcpyHostToDevice));
        engine::Exl3View view{dt,dsuh,dsvh,K,N,K2};
        engine_baseline::exl3_matvec(view,dx,base,nullptr);
        engine::exl3_matvec(view,dx,cand,nullptr);
        HIP_CHECK(hipMemcpy(expected.data(),base,N*sizeof(float),hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(actual.data(),cand,N*sizeof(float),hipMemcpyDeviceToHost));
        float max_abs=0,max_scaled=0;bool finite=true;
        for(int i=0;i<N;++i){float d=std::abs(expected[i]-actual[i]);max_abs=std::max(max_abs,d);max_scaled=std::max(max_scaled,d/std::max(1e-3f,std::abs(expected[i])));finite&=std::isfinite(actual[i]);}
        hipEvent_t begin,end;HIP_CHECK(hipEventCreate(&begin));HIP_CHECK(hipEventCreate(&end));
        std::vector<double>base_ms,cand_ms;
        for(int r=0;r<rounds;++r){
            bool base_first=(r%2==0);
            for(int arm=0;arm<2;++arm){
                bool is_base=(arm==0)==base_first;
                HIP_CHECK(hipEventRecord(begin,nullptr));
                if(is_base)engine_baseline::exl3_matvec(view,dx,base,nullptr);else engine::exl3_matvec(view,dx,cand,nullptr);
                HIP_CHECK(hipEventRecord(end,nullptr));HIP_CHECK(hipStreamSynchronize(nullptr));
                float ms;HIP_CHECK(hipEventElapsedTime(&ms,begin,end));(is_base?base_ms:cand_ms).push_back(ms);
            }
        }
        double bm=median(base_ms),cm=median(cand_ms),bytes=double(trellis.size()*2+K*2+N*2);
        std::cout<<std::setprecision(10)<<"{\"K\":"<<K<<",\"N\":"<<N<<",\"K2\":"<<K2<<",\"device\":"<<device<<",\"seed\":"<<seed
                 <<",\"rounds\":"<<rounds<<",\"finite\":"<<(finite?"true":"false")<<",\"max_abs\":"<<max_abs<<",\"max_scaled\":"<<max_scaled
                 <<",\"baseline_ms\":"<<bm<<",\"candidate_ms\":"<<cm<<",\"speedup\":"<<bm/cm
                 <<",\"baseline_GBps\":"<<bytes/(bm*1e6)<<",\"candidate_GBps\":"<<bytes/(cm*1e6)<<",";
        print_times("baseline_times_ms",base_ms);std::cout<<",";print_times("candidate_times_ms",cand_ms);std::cout<<"}\n";
        HIP_CHECK(hipEventDestroy(begin));HIP_CHECK(hipEventDestroy(end));
        HIP_CHECK(hipFree(dx));HIP_CHECK(hipFree(base));HIP_CHECK(hipFree(cand));HIP_CHECK(hipFree(dsuh));HIP_CHECK(hipFree(dsvh));HIP_CHECK(hipFree(dt));
        return finite&&max_scaled<0.02?0:1;
    }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 2;}
}
