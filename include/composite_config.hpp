#pragma once
#include <algorithm>
#include <cctype>
#include <sstream>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace exasim::composite {
// asmReuse (compositeasmreuse, app.ndims[26]): keep the FP32 Schwarz inverse for this many
// preconditioner setups; 0 rebuilds it at every setup.
constexpr int maxAsmReuse=1000;
// A composite split groups the transformed conserved components. Each group is
// eliminated from the element interior as one block. A coupled group keeps its full
// trace block in H, F and the Schwarz inverse; a trace-diagonal group keeps only the
// coupling of each component with itself there.
constexpr int maxGroups=8, maxSpecies=32, maxComponents=64;
enum Basis : unsigned { unresolved=0, reactingFlow=1, modelBasis=2 };
struct Split {
    unsigned basis=unresolved;
    // reactingFlow: conserved order [rho_1..rho_ns, m_1..m_nd, E]; groups are fixed:
    // flow/thermal (nd+2, coupled) and ns-1 independent composition directions (diagonal).
    int species=0, dependent=0;
    // modelBasis: groups of consecutive transformed components, in order.
    int groups=0, size[maxGroups]={}, diagonal[maxGroups]={};
};
inline Split reactingSplit(int species,int dependent) {
    Split s; s.basis=reactingFlow; s.species=species; s.dependent=dependent; return s;
}
// Before the model contract is resolved, validation assumes the original CNS5air declaration.
inline const Split& legacySplit(){static const Split s=reactingSplit(5,3);return s;}
struct Config { bool enabled=false; int batch=1024; int asmReuse=0; std::vector<int> boundaryCodes; Split split; };

struct Dimensions {
    int nd=0,P=0,PF=0,faces=0,Q=0,NC=0,state=0,other=0;
    unsigned basis=unresolved; int species=0,dependent=0;
    int groups=0,size[maxGroups]={},diagonal[maxGroups]={},base[maxGroups]={},hoff[maxGroups]={},foff[maxGroups]={};
    int N=0,M=0,HS=0,FS=0;
    int Y=0;          // basis doubles per point
    int work=0;       // sequential group workspace doubles per element
    int maxBlock=0;   // largest inverted block (volume or trace)
    int maxMatrices=1;// most inverted matrices per element in one call
    int thermal=0;    // reacting-flow thermal workspace doubles per point
    // Reacting-flow names: flow block and composition block extents.
    int flow=0,AF=0,BF=0,AS=0,BS=0;
};
// Validates the split against the component count and derives every storage extent.
inline Dimensions dimensions(int nd,int P,int PF,int faces,int NC,int state,int other,const Split& split) {
    if(nd<1 || nd>3 || P<1 || PF<1 || faces<1 || NC<1 || state<NC || other<0)
        throw std::invalid_argument("compositehdg: invalid element or component dimensions");
    Dimensions d;
    d.nd=nd;d.P=P;d.PF=PF;d.faces=faces;d.Q=PF*faces;d.NC=NC;d.state=state;d.other=other;d.basis=split.basis;
    if(split.basis==reactingFlow) {
        if(split.species<2 || split.species>maxSpecies || split.dependent<0 || split.dependent>=split.species)
            throw std::invalid_argument("compositehdg: reacting flow needs 2.."+std::to_string(maxSpecies)+" species and a dependent species among them");
        if(NC!=split.species+nd+1)
            throw std::invalid_argument("compositehdg: reacting flow needs ncu = species + nd + 1");
        d.species=split.species;d.dependent=split.dependent;
        d.groups=2;d.size[0]=nd+2;d.diagonal[0]=0;d.size[1]=split.species-1;d.diagonal[1]=1;
        d.Y=2*split.species-1;
    } else if(split.basis==modelBasis) {
        if(split.groups<1 || split.groups>maxGroups || NC>maxComponents)
            throw std::invalid_argument("compositehdg: a model split needs 1.."+std::to_string(maxGroups)+" groups and at most "+std::to_string(maxComponents)+" components");
        int total=0;
        for(int g=0;g<split.groups;++g) {
            if(split.size[g]<1 || (split.diagonal[g]!=0 && split.diagonal[g]!=1))
                throw std::invalid_argument("compositehdg: model split groups need positive sizes and diagonal flags 0/1");
            d.size[g]=split.size[g];d.diagonal[g]=split.diagonal[g];total+=split.size[g];
        }
        if(total!=NC)throw std::invalid_argument("compositehdg: model split group sizes must add up to ncu");
        d.groups=split.groups;d.Y=2*NC*NC;
    } else throw std::invalid_argument("compositehdg: unresolved composite split");
    d.N=P*NC;d.M=d.Q*NC;
    uint64_t hs=0,fs=0,work=0;int base=0;
    for(int g=0;g<d.groups;++g) {
        const uint64_t c=d.size[g],a=uint64_t(P)*c,b=uint64_t(d.Q)*c;
        d.base[g]=base;base+=d.size[g];d.hoff[g]=int(hs);d.foff[g]=int(fs);
        if(d.diagonal[g]){hs+=c*d.Q*d.Q;fs+=c*P*d.Q;d.maxMatrices=std::max<int>(d.maxMatrices,int(c));}
        else{hs+=b*b;fs+=a*b;}
        work=std::max<uint64_t>(work,a*a+3*a*b+b*b+2*a+b);
        d.maxBlock=std::max<int>(d.maxBlock,int(std::max(a,b)));
        if(hs>uint64_t(std::numeric_limits<int>::max()) || work>uint64_t(std::numeric_limits<int>::max()))
            throw std::overflow_error("compositehdg: element block extents exceed a signed 32-bit interface");
    }
    d.HS=int(hs);d.FS=int(fs);d.work=int(work);
    if(d.basis==reactingFlow) {
        d.flow=nd+2;d.AF=P*d.flow;d.BF=d.Q*d.flow;d.AS=P*(d.species-1);d.BS=d.Q*(d.species-1);
        d.thermal=nd+2*state+other+3;
    }
    return d;
}
// Element families (master.ndims[1]): 0 simplex (triangle/tetrahedron), 1 tensor (quadrilateral/hexahedron).
inline int elementFaces(int nd,int elemtype){return elemtype==1?2*nd:nd+1;}
inline int binomial(int n,int k){int v=1;for(int i=1;i<=k;++i)v=v*(n-k+i)/i;return v;}
inline int elementNodes(int nd,int porder,int elemtype){int v=1;if(elemtype==1)for(int i=0;i<nd;++i)v*=porder+1;else v=binomial(porder+nd,nd);return v;}
// Quadrilateral/hexahedral faces.
inline Dimensions dimensions(int nd,int P,int PF,int NC,int state,int other,const Split& split) {
    return dimensions(nd,P,PF,2*nd,NC,state,other,split);
}
// The original CNS5air P2 quadrilateral/hexahedral shape, used by the compiled fast path.
template<int D> struct Shape {
    static_assert(D == 2 || D == 3);
    static constexpr int nd=D, P=D==2?9:27, PF=D==2?3:9, faces=2*D;
    static constexpr int Q=PF*faces, NC=6+D, state=NC*(D+1), other=11+D;
    static constexpr int flow=D+2, N=P*NC, M=Q*NC;
    static constexpr int AF=P*flow, BF=Q*flow, AS=P*4, BS=Q*4;
    static constexpr int HS=BF*BF+4*Q*Q, FS=AF*BF+4*P*Q;
    static constexpr int thermal=nd+2*state+other+3;
};
template<int D> inline Dimensions dimensions() {
    using S=Shape<D>;
    return dimensions(D,S::P,S::PF,S::NC,S::state,S::other,legacySplit());
}
inline int integer(double value,const char* name,int minimum,int maximum) {
    // The solver may be compiled with -ffast-math; std::isfinite can then be
    // folded to true. Inspect IEEE-754 exponent bits before any arithmetic.
    static_assert(sizeof(double)==sizeof(uint64_t) && std::numeric_limits<double>::is_iec559);
    uint64_t bits;
    std::memcpy(&bits,&value,sizeof(bits));
    const bool finite=(bits&UINT64_C(0x7ff0000000000000))!=UINT64_C(0x7ff0000000000000);
    if(!finite || value<minimum || value>maximum || std::floor(value)!=value)
        throw std::invalid_argument(std::string(name)+" must be an integer in ["+
                                    std::to_string(minimum)+","+std::to_string(maximum)+"]");
    return static_cast<int>(value);
}
// Parse these settings before the generic text reader can truncate to int.
inline int parseInteger(const std::string& text,const char* name,int minimum,int maximum) {
    size_t consumed = 0;
    double value;
    try {
        value = std::stod(text, &consumed);
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string(name)+" must be a finite integer");
    }
    if (text.find_first_not_of(" \t\r\n", consumed) != std::string::npos)
        throw std::invalid_argument(std::string(name)+" must be a scalar integer");
    return integer(value,name,minimum,maximum);
}
inline int count(uint64_t value,const char* name) {
    if(value>uint64_t(std::numeric_limits<int>::max()))
        throw std::overflow_error(std::string(name)+" exceeds a signed 32-bit kernel interface");
    return static_cast<int>(value);
}
// Actual boundary-condition codes, not boundary-expression indices. Sorting and
// deduplication make selection order immaterial, including repeated user codes.
template<class T> std::vector<int> boundaryCodes(const std::vector<T>& values) {
    std::vector<int> result;
    for(auto value:values) result.push_back(integer(value,"compositebc",1,2147483647));
    std::sort(result.begin(),result.end());
    result.erase(std::unique(result.begin(),result.end()),result.end());
    count(uint64_t(result.size())+40,"compositebc header extent");
    return result;
}
inline std::vector<int> parseBoundaryCodes(std::string text) {
    auto first=text.find_first_not_of(" \t\r\n"),last=text.find_last_not_of(" \t\r\n");
    if(first==std::string::npos)throw std::invalid_argument("compositebc requires a scalar or list; use [] for none");
    text=text.substr(first,last-first+1);
    const bool list=text.front()=='[';
    if(list) {
        if(text.back()!=']')throw std::invalid_argument("unterminated compositebc list");
        text=text.substr(1,text.size()-2);
    }
    // Accept whitespace or commas between list entries, but not empty comma entries.
    if(!list)return {parseInteger(text,"compositebc",1,2147483647)};
    std::vector<int> result;
    std::string token;
    std::istringstream stream(text);
    bool afterComma=false,haveValue=false;
    while(stream >> std::ws && stream.peek()!=std::char_traits<char>::eof()) {
        if(stream.peek()==',') {
            if(!haveValue || afterComma)throw std::invalid_argument("empty compositebc entry");
            stream.get();afterComma=true;continue;
        }
        token.clear();
        while(stream && stream.peek()!=',' && stream.peek()!=std::char_traits<char>::eof() &&
              !std::isspace(static_cast<unsigned char>(stream.peek())))token+=char(stream.get());
        result.push_back(parseInteger(token,"compositebc",1,2147483647));
        haveValue=true;afterComma=false;
    }
    if(afterComma)throw std::invalid_argument("empty compositebc entry");
    return boundaryCodes(result);
}
// The legacy 40-entry header is byte-for-byte unchanged for an empty selection.
// Slot25 stores the extension length; codes start at40. nsize[0] covers both.
template<class T> void encodeBoundaryCodes(std::vector<T>& header,const std::vector<int>& values) {
    auto codes=boundaryCodes(values);
    header.resize(40+codes.size(),T{});
    header[25]=static_cast<T>(codes.size());
    std::copy(codes.begin(),codes.end(),header.begin()+40);
}
template<class T> std::vector<int> decodeBoundaryCodes(const T* header,size_t length) {
    if(length<=25)return {};
    int n=integer(header[25],"compositebc list length",0,2147483647);
    if(!n)return {};
    if(length<40 || size_t(n)>length-40)
        throw std::invalid_argument("truncated compositebc header extension");
    return boundaryCodes(std::vector<T>(header+40,header+40+n));
}
// Validate before the legacy app reader rounds double metadata into Int.
inline void validateBoundaryHeader(std::istream& in,int length) {
    if(length<=25)return;
    const auto start=in.tellg();
    in.seekg(start+std::streamoff(25*sizeof(double)));
    double raw=0.;in.read(reinterpret_cast<char*>(&raw),sizeof(double));
    if(!in)throw std::invalid_argument("unable to read compositebc list length");
    int n=integer(raw,"compositebc list length",0,2147483647);
    if(n && (length<40 || n>length-40))
        throw std::invalid_argument("truncated compositebc header extension");
    if(n)in.seekg(start+std::streamoff(40*sizeof(double)));
    for(int j=0;j<n;++j) {
        in.read(reinterpret_cast<char*>(&raw),sizeof(double));
        if(!in)throw std::invalid_argument("unable to read compositebc code");
        integer(raw,"compositebc",1,2147483647);
    }
    in.seekg(start);
}
inline Config decodeValues(double mode,double cap) {
    Config config;
    config.enabled=integer(mode,"compositehdg",0,1)!=0;
    // Binary metadata compatibility: zero means an unset, formerly reserved
    // app.bin slot, including a missing slot supplied by decode(). Explicit
    // frontend/text settings and new binary writers require a positive cap;
    // zero is not a valid user-requested batch size.
    const int checkedCap=integer(cap,"compositebatchsize",0,2147483647);
    config.batch=checkedCap==0?1024:checkedCap;
    return config;
}
template<class App,class=void> struct HasSplit:std::false_type{};
template<class App> struct HasSplit<App,std::void_t<decltype(std::declval<const App&>().compositeSplit)>>:std::true_type{};
template<class App> Config decode(const App& app) {
    // Lightweight native callers may not populate the optional app.bin header.
    if(!app.nsize || !app.ndims)return {};
    auto config=decodeValues(app.nsize[0]>23?app.ndims[23]:0,
                             app.nsize[0]>24?app.ndims[24]:0);
    config.boundaryCodes=decodeBoundaryCodes(app.ndims,app.nsize[0]);
    config.asmReuse=app.nsize[0]>26?integer(app.ndims[26],"compositeasmreuse",0,maxAsmReuse):0;
    // The split is not stored in app.bin: readInput resolves it from the model contract.
    if constexpr(HasSplit<App>::value)config.split=app.compositeSplit;
    return config;
}
// Call only on host-resident app metadata (before GPU staging/allocation).
// Auxiliary scalar/elasticity models reread the same app.bin, so this initial
// composite implementation rejects options that would construct those models.
template<class App> void validateOptions(const Config& config,const App& app) {
    if(!config.enabled)return;
    if(app.szavfilterparam>0) {
        if(!app.avfilterparam)
            throw std::invalid_argument("compositehdg: missing AV filter parameters");
        if(integer(app.avfilterparam[0],"AVsmoothingMethod",0,1)!=0)
            throw std::invalid_argument("compositehdg does not yet support Helmholtz AV smoothing; use AVsmoothingMethod=0");
    }
    if(app.szmeshadaptparam>0) {
        if(!app.meshadaptparam)
            throw std::invalid_argument("compositehdg: missing mesh-adaptation parameters");
        if(integer(app.meshadaptparam[0],"meshadapt",0,1)!=0)
            throw std::invalid_argument("compositehdg does not yet support mesh adaptation");
    }
}
inline const Split& splitOrLegacy(const Config& config){return config.split.basis==unresolved?legacySplit():config.split;}
// Per-element temporary extent of one assembly batch (full H and F, or the group workspace).
inline uint64_t batchTemporary(const Dimensions& d){
    return std::max<uint64_t>(uint64_t(d.M)*d.M+uint64_t(d.N)*d.M,uint64_t(d.work));
}
template<class Scalar,class App,class Master>
void validateShape(const Config& config,const App& app,const Master& master) {
    if(!config.enabled)return;
    validateOptions(config,app);
    if(app.nsize[0]<14 || app.nsize[1]<7 || app.nsize[2]<29)
        throw std::invalid_argument("compositehdg requires complete app dimensions, flags and problem settings");
    const int nd=master.ndims[0],elemtype=master.ndims[1],porder=master.ndims[3];
    if(!std::is_same_v<Scalar,double> || app.problem[0]!=1 || (nd!=2 && nd!=3) ||
       (elemtype!=0 && elemtype!=1) || porder<1 ||
       master.ndims[5]!=elementNodes(nd,porder,elemtype) || master.ndims[6]!=elementNodes(nd-1,porder,elemtype) ||
       app.flag[6]!=1 || app.problem[28]!=0 || app.flag[3]!=0)
        throw std::invalid_argument("compositehdg requires double HDG on triangles/tetrahedra or quadrilaterals/hexahedra, elemental ASM, no coupled interfaces/debug dumps");
    const auto& split=splitOrLegacy(config);
    const auto d=dimensions(nd,master.ndims[5],master.ndims[6],elementFaces(nd,elemtype),int(app.ndims[6]),int(app.ndims[5]),int(app.ndims[9]),split);
    if(app.ndims[5]!=d.NC*(nd+1) || app.ndims[7]!=d.NC*nd || app.ndims[10]!=d.NC || app.ndims[11]!=nd ||
       (split.basis==reactingFlow && app.ndims[13]!=1))
        throw std::invalid_argument("compositehdg requires HDG with gradients (nc = ncu*(nd+1)); reacting flow also needs one w field (temperature)");
    if(app.nsize[2]>34 && app.problem[34]!=0)
        throw std::invalid_argument("compositehdg does not support nonmatching interfaces");
    if(app.szinteractions>0)
        throw std::invalid_argument("compositehdg does not support generalized coupled interactions");
    // Cap bound is a supported temporary-count limit, not a power-of-two rule.
    // Validate requested cap as well as effective block: an unsafe request must
    // not pass only because today's partition happens to be small.
    count(uint64_t(config.batch)*batchTemporary(d),"compositebatchsize temporary count");
}
inline void checkTemporaryCounts(const Dimensions& d,int block,int elements,int faceblock,int cg,int nge,int ngf) {
    if(block<0 || elements<0 || faceblock<0 || cg<0 || nge<0 || ngf<0)
        throw std::invalid_argument("negative composite allocation dimension");
    count(uint64_t(block)*d.M*d.M,"full H workspace");
    count(uint64_t(block)*d.work,"field workspace");
    count(uint64_t(block)*nge*(d.nd+1)*d.NC*d.P,"volume derivative workspace");
    count(uint64_t(block)*ngf*d.faces*(uint64_t(d.NC)*(d.nd+1)*(d.state+d.NC+2)+d.other),"face derivative workspace");
    count(uint64_t(elements)*d.P*d.other*2,"nodal workspace");
    count(uint64_t(elements)*d.P*d.state,"state extent");
    count(uint64_t(faceblock)*d.PF*d.PF*d.NC*d.NC,"face factor workspace");
    count(uint64_t(cg)*2,"CG workspace");
}
template<class App,class Master> Dimensions dimensions(const Config& config,const App& app,const Master& master) {
    return dimensions(master.ndims[0],master.ndims[5],master.ndims[6],elementFaces(master.ndims[0],master.ndims[1]),
                      int(app.ndims[6]),int(app.ndims[5]),int(app.ndims[9]),splitOrLegacy(config));
}
} // namespace exasim::composite
