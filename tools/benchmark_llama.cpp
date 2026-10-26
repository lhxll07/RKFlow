// Fixed-token full-model benchmark using stock llama.cpp's public API.
// Identical input corpus and timing definitions as benchmark_rkllm.cpp.
#include "llama.h"
#include "ggml-backend.h"
#include "ggml_node_profile.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <dlfcn.h>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a,Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
struct Case {std::string name;std::vector<llama_token> ids;};
int main(int argc,char** argv) {
    if(argc!=10 && argc!=11) {
        std::cerr<<"Usage: benchmark_llama model ctx new rounds warmups cases threads ubatch gpu_layers [diagnostic_profile.json]\n";
        return 2;
    }
    int context=std::atoi(argv[2]),nt=std::atoi(argv[3]),rounds=std::atoi(argv[4]),warm=std::atoi(argv[5]);
    int threads=std::atoi(argv[7]),ubatch=std::atoi(argv[8]),layers=std::atoi(argv[9]);
    if(context<128||nt<2||rounds<1||warm<0||threads<1||threads>8||ubatch<1||ubatch>context)return 2;
    std::ifstream source(argv[6]);if(!source)return 2;
    std::vector<Case> cases;std::string line;
    while(std::getline(source,line)) {
        auto tab=line.find('\t');if(tab==std::string::npos)return 2;
        Case item;item.name=line.substr(0,tab);
        for(unsigned char c:item.name)if(!((c>='a' && c<='z') || (c>='A' && c<='Z') || (c>='0' && c<='9') || c=='_' || c=='-'))return 2;
        std::istringstream ids(line.substr(tab+1));std::string part;
        while(std::getline(ids,part,',')) {
            char* end=nullptr;long id=std::strtol(part.c_str(),&end,10);
            if(part.empty()||*end||id<0||id>std::numeric_limits<llama_token>::max())return 2;
            item.ids.push_back(id);
        }
        if(item.ids.empty()||item.ids.size()+nt>static_cast<size_t>(context))return 2;
        cases.push_back(std::move(item));
    }
    if(cases.empty())return 2;
    auto phase=reinterpret_cast<void(*)(const char*,const char*,int)>(dlsym(RTLD_DEFAULT,"rkperf_phase"));
    if(phase)phase("init_start","",0);
    ggml_backend_load_all_from_path(std::getenv("LLAMA_BENCH_BACKEND_DIR"));llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=layers;
    auto init=Clock::now();auto* model=llama_model_load_from_file(argv[1],mp);
    if(!model)return 1;
    auto cp=llama_context_default_params();cp.n_ctx=context;cp.n_batch=context;cp.n_ubatch=ubatch;
    cp.n_threads=threads;cp.n_threads_batch=threads;cp.n_seq_max=1;cp.no_perf=false;
    GgmlNodeProfile profile;
    const bool profiling=argc==11;
    if(profiling){cp.cb_eval=GgmlNodeProfile::callback;cp.cb_eval_user_data=&profile;}
    const char* fa=std::getenv("LLAMA_BENCH_FLASH_ATTN");
    bool flash=fa && std::string(fa)=="1";
    cp.flash_attn_type=flash?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto* ctx=llama_init_from_model(model,cp);
    if(!ctx){llama_model_free(model);return 1;}
    auto* vocab=llama_model_get_vocab(model);int nv=llama_vocab_n_tokens(vocab);
    for(const auto& item:cases)for(llama_token token:item.ids)if(token>=nv){llama_free(ctx);llama_model_free(model);llama_backend_free();return 2;}
    if(phase)phase("init_end","",0);
    std::cout<<"LLAMA_BENCH_INIT={\"load_ms\":"<<ms(init,Clock::now())
             <<",\"threads\":"<<threads<<",\"ubatch\":"<<ubatch<<",\"gpu_layers\":"<<layers
             <<",\"flash_attention_requested\":"<<(flash?"true":"false")<<",\"vocab\":"<<nv<<",\"history\":false,\"ignore_eos\":true}\n"<<std::flush;
    if(profiling)std::cout<<"LLAMA_BENCH_DIAGNOSTIC={\"per_node_synchronization\":true,\"timing_not_comparable\":true}\n"<<std::flush;
    bool valid=true;
    for(int round=-warm;round<rounds && valid;++round)for(size_t i=0;i<cases.size() && valid;++i) {
        auto& item=cases[round%2==0?i:cases.size()-1-i];
        llama_memory_clear(llama_get_memory(ctx),true);llama_synchronize(ctx);
        llama_perf_context_reset(ctx);
        std::vector<llama_token> tokens;std::vector<double> events;
        if(phase)phase("run_start",item.name.c_str(),round);
        auto start=Clock::now();auto batch=llama_batch_get_one(item.ids.data(),item.ids.size());
        if(profiling)profile.begin("prefill",round<0);
        int status=llama_decode(ctx,batch);
        for(int j=0;j<nt && status==0;++j) {
            llama_synchronize(ctx);float* logits=llama_get_logits_ith(ctx,-1);
            if(!logits){status=-1;break;}
            llama_token selected=0;float best=-INFINITY;
            for(int v=0;v<nv;++v){if(logits[v]>best){selected=v;best=logits[v];}}
            if(!std::isfinite(best)){status=-2;break;}
            if(j==0 && phase)phase("first_token",item.name.c_str(),round);
            tokens.push_back(selected);events.push_back(ms(start,Clock::now()));
            if(j+1<nt) {if(profiling)profile.begin("decode",round<0);auto next=llama_batch_get_one(&tokens.back(),1);status=llama_decode(ctx,next);}
        }
        if(phase)phase("run_end",item.name.c_str(),round);
        double wall=ms(start,Clock::now()),ttft=events.empty()?0:events.front();
        double decode=events.size()<2?0:events.back()-ttft;
        bool ok=status==0 && tokens.size()==static_cast<size_t>(nt);valid=valid&&ok;
        auto perf=llama_perf_context(ctx);
        std::cout<<"LLAMA_BENCH_RUN={\"case\":\""<<item.name<<"\",\"round\":"<<round
                 <<",\"warmup\":"<<(round<0?"true":"false")<<",\"valid\":"<<(ok?"true":"false")
                 <<",\"status\":"<<status<<",\"input_tokens\":"<<item.ids.size()<<",\"output_tokens\":"<<tokens.size()
                 <<",\"wall_ms\":"<<wall<<",\"ttft_ms\":"<<ttft<<",\"decode_events_ms\":"<<decode
                 <<",\"decode_events_tps\":"<<(decode>0?1000*(tokens.size()-1)/decode:0)
                 <<",\"prefill_ms\":"<<perf.t_p_eval_ms<<",\"generate_ms\":"<<perf.t_eval_ms<<",\"tokens\":[";
        for(size_t j=0;j<tokens.size();++j){if(j)std::cout<<',';std::cout<<tokens[j];}
        std::cout<<"]}\n"<<std::flush;
    }
    std::ifstream mappings("/proc/self/maps");std::string mapping;bool vendor=false;
    while(std::getline(mappings,mapping))if(mapping.find("librkllmrt")!=std::string::npos || mapping.find("librknnrt")!=std::string::npos)vendor=true;
    std::cout<<"LLAMA_BENCH_BACKEND={\"official_runtime_mapped\":"<<(vendor?"true":"false")<<"}\n"<<std::flush;
    const bool profile_written=!profiling || profile.write(argv[10]);
    llama_free(ctx);llama_model_free(model);llama_backend_free();return valid && !vendor && profile_written?0:1;
}
