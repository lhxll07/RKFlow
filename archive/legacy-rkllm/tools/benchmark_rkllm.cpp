// Fixed-token RKLLM benchmark. Uses the public Runtime API; no Toolkit required.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <dlfcn.h>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "rkllm.h"
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b-a).count();
}
using PhaseHook=void(*)(const char*,const char*,int);
static PhaseHook phase_hook=nullptr;
struct Capture {
    std::string case_name;
    int round=0;
    Clock::time_point start;
    std::vector<int32_t> tokens;
    std::vector<double> event_ms;
    RKLLMPerfStat perf{};
    bool finished=false, error=false, collect_tokens=true;
};
static int callback(RKLLMResult* r, void* data, LLMCallState state) {
    auto& c=*static_cast<Capture*>(data);
    if (state==RKLLM_RUN_FINISH) { c.finished=true; if(r) c.perf=r->perf; }
    if (state==RKLLM_RUN_ERROR) c.error=true;
    if ((state==RKLLM_RUN_NORMAL || state==RKLLM_RUN_WAITING) && c.collect_tokens && r && r->token_id>=0) {
        if(c.tokens.empty() && phase_hook) phase_hook("first_token",c.case_name.c_str(),c.round);
        c.tokens.push_back(r->token_id);
        c.event_ms.push_back(ms(c.start,Clock::now()));
    }
    return 0;
}
struct InputCase { std::string name; std::vector<int32_t> ids; };
int main(int argc,char** argv) {
    if(argc!=7) {
        std::cerr<<"Usage: benchmark_rkllm model context new_tokens rounds warmup_rounds cases.tsv\n";
        return 2;
    }
    int context=std::atoi(argv[2]),new_tokens=std::atoi(argv[3]);
    int prefix_chunk=0;
    if(const char* value=std::getenv("RKPERF_PREFILL_CHUNK")) {
        prefix_chunk=std::atoi(value);if(prefix_chunk<0 || prefix_chunk>64)return 2;
    }
    bool clear_each=prefix_chunk>0 || std::getenv("RKPERF_CLEAR_EACH_RUN");
    int rounds=std::atoi(argv[4]),warmups=std::atoi(argv[5]);
    if(context<128 || new_tokens<2 || rounds<1 || warmups<0) return 2;
    std::ifstream source(argv[6]);
    if(!source) return 2;
    std::vector<InputCase> cases;
    std::string line;
    while(std::getline(source,line)) {
        auto tab=line.find('\t'); if(tab==std::string::npos) return 2;
        InputCase item; item.name=line.substr(0,tab);
        for(unsigned char c:item.name)if(!((c>='a' && c<='z') || (c>='A' && c<='Z') || (c>='0' && c<='9') || c=='_' || c=='-'))return 2;
        std::istringstream ids(line.substr(tab+1)); std::string part;
        while(std::getline(ids,part,',')) {
            char* end=nullptr; long id=std::strtol(part.c_str(),&end,10);
            if(part.empty()||*end||id<0||id>=248320) return 2;
            item.ids.push_back(static_cast<int32_t>(id));
        }
        if(item.ids.empty() || item.ids.size()+new_tokens>static_cast<size_t>(context)) return 2;
        cases.push_back(std::move(item));
    }
    if(cases.empty()) return 2;
    phase_hook=reinterpret_cast<PhaseHook>(dlsym(RTLD_DEFAULT,"rkperf_phase"));
    if(phase_hook)phase_hook("init_start","",0);
    Capture capture;
    RKLLMParam param=rkllm_createDefaultParam();
    param.model_path=argv[1]; param.max_context_len=context; param.max_new_tokens=new_tokens;
    param.top_k=1; param.top_p=1; param.temperature=1; param.repeat_penalty=1;
    param.frequency_penalty=0; param.presence_penalty=0; param.mirostat=0;
    param.skip_special_token=true; param.ignore_eos_token=true; param.is_async=false;
    param.extend_param.n_batch=1;
    param.extend_param.enabled_cpus_num=4; param.extend_param.enabled_cpus_mask=0xf0;
    if(const char* value=std::getenv("RKPERF_CPU_THREADS")) {
        int n=std::atoi(value);if(n<1||n>8)return 2;
        param.extend_param.enabled_cpus_num=n;
    }
    if(const char* value=std::getenv("RKPERF_CPU_MASK")) {
        char* end=nullptr;auto mask=std::strtoul(value,&end,0);
        if(*end || !mask || mask>255)return 2;
        param.extend_param.enabled_cpus_mask=mask;
    }
    RKLLMCallback callbacks{}; callbacks.result_callback=callback;
    callbacks.result_userdata=&capture;
    LLMHandle handle=nullptr;
    auto init_start=Clock::now();
    int init=rkllm_init(&handle,&param,&callbacks);
    double init_ms=ms(init_start,Clock::now());
    if(phase_hook)phase_hook("init_end","",0);
    if(init || !handle) { std::cerr<<"init failed: "<<init<<'\n'; return 1; }
    if(rkllm_set_chat_template(handle,"","","")!=0) {rkllm_destroy(handle); return 1;}
    std::cout<<"BENCH_INIT={\"load_ms\":"<<init_ms<<",\"new_tokens\":"<<new_tokens
             <<",\"cpu_mask\":"<<param.extend_param.enabled_cpus_mask
             <<",\"cpu_threads\":"<<int(param.extend_param.enabled_cpus_num)<<",\"ignore_eos\":true}\n"<<std::flush;
    bool valid=true;
    for(int round=-warmups;round<rounds;++round) {
        // Alternate corpus traversal between rounds; never benchmark one repeated prompt only.
        for(size_t index=0;index<cases.size();++index) {
            size_t selected=(round%2==0)?index:cases.size()-1-index;
            auto& item=cases[selected];
            if(clear_each && rkllm_clear_kv_cache(handle,0,nullptr,nullptr)!=0) {valid=false;break;}
            capture=Capture{}; capture.case_name=item.name;capture.round=round;
            if(phase_hook)phase_hook("run_start",item.name.c_str(),round);
            capture.start=Clock::now();
            RKLLMInput input{}; input.input_type=RKLLM_INPUT_TOKEN;
            input.token_input.input_ids=item.ids.data(); input.token_input.n_tokens=item.ids.size();
            input.role="user";
            RKLLMInferParam infer{}; infer.mode=RKLLM_INFER_GENERATE;
            infer.keep_history=0; infer.max_new_tokens=new_tokens;
            int prefix_tokens=0,cache_after_prefix=0;double prefix_ms=0;
            if(prefix_chunk>0 && item.ids.size()>static_cast<size_t>(prefix_chunk)) {
                input.token_input.n_tokens=prefix_chunk;infer.mode=RKLLM_INFER_GET_LAST_HIDDEN_LAYER;
                capture.collect_tokens=false;
                auto before=Clock::now();int prefix_status=rkllm_run(handle,&input,&infer,&capture);
                prefix_ms=ms(before,Clock::now());prefix_tokens=capture.perf.prefill_tokens;
                if(prefix_status || capture.error || !capture.finished ||
                   rkllm_get_kv_cache_size(handle,&cache_after_prefix)!=0 || cache_after_prefix!=prefix_chunk) {
                    std::cerr<<"Staged prefill failed: status="<<prefix_status<<" cache="<<cache_after_prefix<<"\n";
                    valid=false;break;
                }
                capture.finished=false;capture.error=false;capture.perf=RKLLMPerfStat{};capture.collect_tokens=true;
                input.token_input.n_tokens=item.ids.size();infer.mode=RKLLM_INFER_GENERATE;
                if(phase_hook)phase_hook("prefix_finished",item.name.c_str(),round);
            }
            int status=rkllm_run(handle,&input,&infer,&capture);
            double wall=ms(capture.start,Clock::now());
            if(phase_hook)phase_hook("run_end",item.name.c_str(),round);
            bool ok=status==0 && capture.finished && !capture.error
                    && capture.tokens.size()==static_cast<size_t>(new_tokens);
            valid=valid && ok;
            double ttft=capture.event_ms.empty()?0:capture.event_ms.front();
            double decode=capture.event_ms.size()<2?0:capture.event_ms.back()-ttft;
            std::cout<<"BENCH_RUN={\"case\":\""<<item.name<<"\",\"round\":"<<round
                     <<",\"warmup\":"<<(round<0?"true":"false")<<",\"valid\":"<<(ok?"true":"false")
                     <<",\"status\":"<<status<<",\"input_tokens\":"<<item.ids.size()
                     <<",\"output_tokens\":"<<capture.tokens.size()<<",\"wall_ms\":"<<wall
                     <<",\"ttft_ms\":"<<ttft<<",\"decode_events_ms\":"<<decode
                     <<",\"decode_events_tps\":"<<(decode>0?1000*(capture.tokens.size()-1)/decode:0)
                     <<",\"prefix_ms\":"<<prefix_ms<<",\"prefix_tokens\":"<<prefix_tokens
                     <<",\"cache_after_prefix\":"<<cache_after_prefix
                     <<",\"prefill_ms\":"<<capture.perf.prefill_time_ms
                     <<",\"prefill_tokens\":"<<capture.perf.prefill_tokens
                     <<",\"total_prefill_tokens\":"<<prefix_tokens+capture.perf.prefill_tokens
                     <<",\"generate_ms\":"<<capture.perf.generate_time_ms
                     <<",\"generate_tokens\":"<<capture.perf.generate_tokens
                     <<",\"memory_mb\":"<<capture.perf.memory_usage_mb<<",\"tokens\":[";
            for(size_t n=0;n<capture.tokens.size();++n) {if(n)std::cout<<',';std::cout<<capture.tokens[n];}
            std::cout<<"]}\n"<<std::flush;
            if(!ok) break;
        }
        if(!valid) break;
    }
    int destroyed=rkllm_destroy(handle);
    return valid && destroyed==0?0:1;
}
