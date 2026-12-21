// compositehdg / compositeasmreuse rank agreement (rank_agreement.hpp), run on 2 ranks:
// a disagreement must throw on every rank (no rank may be left waiting in a collective).
#include <backend/Discretization/CompositeHDG/rank_agreement.hpp>
#include <cstdio>
#include <string>
static bool throws(int enabled,int reuse,const char* expected){
 try{fieldsplit::checkRankAgreement(enabled,reuse,MPI_COMM_WORLD);}
 catch(const std::runtime_error& e){return std::string(e.what()).find(expected)!=std::string::npos;}
 return false;
}
int main(int argc,char** argv){
 MPI_Init(&argc,&argv);int rank=0,size=1;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);
 int ok=size>=2;
 try{fieldsplit::checkRankAgreement(1,2,MPI_COMM_WORLD);fieldsplit::checkRankAgreement(0,0,MPI_COMM_WORLD);}catch(...){ok=0;}
 ok&=throws(1,rank==0?0:2,"compositeasmreuse");   // reuse off on rank 0, 2 elsewhere
 ok&=throws(rank==0?0:1,0,"compositehdg");         // composite off on rank 0 only
 int all=0;MPI_Allreduce(&ok,&all,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
 if(rank==0)std::printf(all?"COMPOSITE_RANK_AGREEMENT_PASS ranks=%d\n":"COMPOSITE_RANK_AGREEMENT_FAIL ranks=%d\n",size);
 MPI_Finalize();return all?0:1;
}
