// Composite controls that decide whether a rank enters a collective must agree on every
// rank of the communicator before the first such collective. compositehdg decides
// whether the composite context (and its boundary/reuse collectives) exists at all;
// compositeasmreuse decides whether schwarz() enters its refresh MPI_Allreduce. Called
// on every rank during setup, whether or not composite mode is enabled locally, so a
// disagreement fails on all ranks instead of hanging the first solve.
#pragma once
#include <mpi.h>
#include <stdexcept>
namespace fieldsplit {
inline void checkRankAgreement(int enabled,int asmReuse,MPI_Comm comm){
 const int values[2]={enabled,asmReuse};int lower[2],upper[2];
 MPI_Allreduce(values,lower,2,MPI_INT,MPI_MIN,comm);
 MPI_Allreduce(values,upper,2,MPI_INT,MPI_MAX,comm);
 if(lower[0]!=upper[0])throw std::runtime_error("compositehdg must agree on all ranks");
 if(lower[1]!=upper[1])throw std::runtime_error("compositeasmreuse must agree on all ranks");
}
}
