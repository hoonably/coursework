// Scan the full three-future product. One axis is contiguous for each scene/lane.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <tuple>
#include <vector>

constexpr int nscene=20, lanes=4, branch=512, max_calls=42;
constexpr int cells=3*nscene*lanes*branch;
constexpr double score_slack=2e-6;

struct Entry {
    int errors=nscene+1;
    double gap=1e100;
    int a=0,b=0,c=0;
    bool operator<(const Entry& rhs) const {
        return std::tie(errors,gap,a,b,c)<std::tie(rhs.errors,rhs.gap,rhs.a,rhs.b,rhs.c);
    }
};

int main(int argc,char** argv) {
    if(argc!=2) throw std::runtime_error("usage: search_value replay.bin");
    std::ifstream in(argv[1],std::ios::binary);
    std::vector<double> sums(cells);
    std::vector<unsigned char> counts(cells);
    std::array<int,branch> cost{};
    std::array<double,nscene*lanes> gaps{};
    std::array<unsigned char,nscene*lanes> exceed{};
    auto read=[&](auto& a) {
        auto n=sizeof(a[0])*a.size();
        if(!in.read(reinterpret_cast<char*>(a.data()), n)) throw std::runtime_error("Incomplete value cache input");
    };
    read(sums); read(counts); read(cost); read(gaps); read(exceed);
    std::array<Entry,max_calls+1> lower{},upper{};
    #pragma omp parallel
    {
        std::array<Entry,max_calls+1> local_lower{},local_upper{};
        #pragma omp for schedule(static)
        for(int ab=0;ab<branch*branch;++ab) {
            int a=ab/branch,b=ab%branch;
            std::array<int,branch> lo_n{},hi_n{};
            std::array<double,branch> lo_d{},hi_d{};
            for(int s=0;s<nscene;++s) {
                double pair_sum[lanes]; int pair_count[lanes];
                for(int lane=0;lane<lanes;++lane) {
                    int j=(s*lanes+lane)*branch;
                    pair_sum[lane]=sums[j+a]+sums[j+b+nscene*lanes*branch];
                    pair_count[lane]=counts[j+a]+counts[j+b+nscene*lanes*branch];
                }
                #pragma omp simd
                for(int c=0;c<branch;++c) {
                    double score[lanes]; int best=0;
                    for(int lane=0;lane<lanes;++lane) {
                        int j=((2*nscene+s)*lanes+lane)*branch+c;
                        int count=pair_count[lane]+counts[j];
                        score[lane]=count>=8?(pair_sum[lane]+sums[j])/std::max(1,count):0.;
                        if(score[lane]>score[best]) best=lane;
                    }
                    int k=s*lanes+best;
                    int low_n=exceed[k],high_n=exceed[k];
                    double low_d=gaps[k],high_d=gaps[k];
                    // At zero the majority threshold fixes the exact score and tie-break.
                    // At positive scores keep only ties within a conservative FP32 error bound.
                    if(score[best]>0.) {
                        for(int lane=0;lane<lanes;++lane) {
                            if(score[lane]>0. && score[best]-score[lane]<=score_slack) {
                                int l=s*lanes+lane;
                                low_n=std::min(low_n,int(exceed[l])); high_n=std::max(high_n,int(exceed[l]));
                                low_d=std::min(low_d,gaps[l]); high_d=std::max(high_d,gaps[l]);
                            }
                        }
                    }
                    lo_n[c]+=low_n;hi_n[c]+=high_n;lo_d[c]+=low_d;hi_d[c]+=high_d;
                }
            }
            for(int c=0;c<branch;++c) {
                int n=cost[a]+cost[b]+cost[c];
                Entry l{lo_n[c],lo_d[c],a,b,c},u{hi_n[c],hi_d[c],a,b,c};
                if(l<local_lower[n]) local_lower[n]=l;
                if(u<local_upper[n]) local_upper[n]=u;
            }
        }
        #pragma omp critical
        for(int n=0;n<=max_calls;++n) {
            if(local_lower[n]<lower[n]) lower[n]=local_lower[n];
            if(local_upper[n]<upper[n]) upper[n]=local_upper[n];
        }
    }
    std::cout.precision(17);
    for(int n=0;n<=max_calls;++n) {
        if(upper[n].errors>nscene) continue;
        const auto& best=upper[n];
        std::cout<<n<<' '<<lower[n].errors<<' '<<best.errors<<' '
                 <<lower[n].gap<<' '<<best.gap<<' '<<best.a<<' '<<best.b<<' '<<best.c<<'\n';
    }
}
