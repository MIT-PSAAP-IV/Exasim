/*
    CNonlinearSolver -- the PTC (LDG) and Newton (HDG) nonlinear iterations, extracted from
    CSolution (the "nonlinear solver" half of the CSolution split). Method bodies are unchanged;
    the referenced members keep the same names (disc/residual/assembler/prec/solv/writer), so only
    the class qualifier changed.
*/
#ifndef __NONLINEARSOLVER
#define __NONLINEARSOLVER

#include "nonlinearsolver.h"
#include "newton_gmres_cap.hpp"
#include "newton_schedule.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

// HDG Newton reduced-basis (RB) update policy, EXASIM_RB_POLICY:
//   all       (default) add every accepted Newton correction alpha*x.
//   converged add a correction only when its linear solve met its tolerance,
//             so truncated (iteration-capped) solves never enter the basis.
//   stage     add one vector per converged stage solve: the sum of that
//             stage's accepted corrections (u_final - u_initial on the trace).
// The RB only supplies the GMRES initial guess; Newton updates, residuals and
// tolerances are unchanged by every policy.
enum class HdgRBPolicy {All, Converged, Stage};
inline HdgRBPolicy hdg_rb_policy() {
    static const HdgRBPolicy value=[] {
        const char* p=std::getenv("EXASIM_RB_POLICY");
        if(!p || !*p || std::string(p)=="all")return HdgRBPolicy::All;
        if(std::string(p)=="converged")return HdgRBPolicy::Converged;
        if(std::string(p)=="stage")return HdgRBPolicy::Stage;
        throw std::runtime_error("EXASIM_RB_POLICY must be all, converged, or stage");
    }();
    return value;
}

template <class M>
SolveStatus CNonlinearSolver<M>::PTCsolver(ofstream &out, Int backend)
{
    Int N = disc.common.sizes.ndof1;
    Int it = 0, maxit = disc.common.solverparams.nonlinearSolverMaxIter;
    dstype nrmr, tol;
    tol = disc.common.solverparams.nonlinearSolverTol; // tolerance for the residual

    // Outer nonlinear evaluations retain the fail-fast policy. Only the
    // temporary RB guesses inside linearSolve may recover from non-finite data.
    // Save the failing u/q/w before any auxiliary rollback can replace it.
    const auto saveAndExit = [&](const char* message) {
        string filename = disc.common.fileout + "_np" + NumberToString(disc.common.mpiRank) + ".bin";
        writearray2file(filename, disc.sol.udg, disc.common.sizes.ndofudg1, backend);
        if (disc.common.components.ncw > 0) {
            string filename1 = disc.common.fileout + "_w_np" + NumberToString(disc.common.mpiRank) + ".bin";
            writearray2file(filename1, disc.sol.wdg, disc.common.grid.npe*disc.common.components.ncw*disc.common.meshsizes.ne1, backend);
        }
        writer.crashDump(backend);
        error(message);
    };
    const auto checkResidual = [&]() {
        if (!is_finite_bitwise(nrmr) || nrmr > 1.0e6)
            saveAndExit("Residual norm exceeds 1e6 or is non-finite. Save and exit.");
    };

    nrmr = PNORM(disc.common.cublasHandle, N, solv.sys.u, backend);
    if (disc.common.mpiRank==0)
        cout<<"Newton Iteration: "<<it<<",  Solution Norm: "<<nrmr<<endl;                                               

    // compute both the residual vector and sol.udg
    residual.evalResidual(solv.sys.r, solv.sys.u, backend);
    nrmr = PNORM(disc.common.cublasHandle, N, solv.sys.r, backend);
    if (disc.common.mpiRank==0)
        cout<<"Newton Iteration: "<<it<<",  Residual Norm: "<<nrmr<<endl;
    checkResidual();
    if (nrmr == zero || nrmr < tol) {
        // Later DIRK stages reuse the stage-zero block preconditioner. Even
        // when this stage needs no Newton update, establish that cache.
        if (disc.common.spatialScheme == 0 && disc.common.solverparams.preconditioner == 1 &&
                disc.common.timeparams.tdep == 1 && disc.common.timestate.currentstage == 0)
            prec.ComputeLDGPreconditioner(disc, disc.res.K, solv.sys.u, backend);
        return {true, true, 0};
    }

    // use PTC to solve the system: R(u) = 0
    for (it=0; it<maxit; it++) {
        double ldgIterationStart = SolutionBenchmarkStart(backend);
        double ldgPreconditionerTime = 0.0;
        double linearSolverTime = 0.0;
        double residualEvalTime = 0.0;
        double t0;

        // Build the LDG block-Jacobi preconditioner for the current state.
        if ((disc.common.spatialScheme == 0) && (disc.common.solverparams.preconditioner == 1)) {
            t0 = SolutionBenchmarkStart(backend);
            if (disc.common.timeparams.tdep==1) {
                if (it==0 && disc.common.timestate.currentstage==0) prec.ComputeLDGPreconditioner(disc, disc.res.K, solv.sys.u, backend);
            } else
                prec.ComputeLDGPreconditioner(disc, disc.res.K, solv.sys.u, backend);
            ldgPreconditionerTime += SolutionBenchmarkStop(t0, backend);
        }

        AuxiliaryStateSnapshot<dstype> auxiliary(disc.sol.wdg,
                disc.common.components.ncw > 0 ? disc.sol.szwdg : 0);
        dstype nrm0 = nrmr;

        int status = 0;
        const dstype minAlpha = 1.0e-12;
        const Int maxLinearAttempts = 4;
        const dstype configuredMatvecTol = disc.common.solverparams.matvecTol;
        dstype alpha = one;
        bool acceptedStep = false;

        for (Int attempt = 0; attempt < maxLinearAttempts; attempt++) {
            // solve the linear system: (lambda*B + J(u))x = -R(u)
            t0 = SolutionBenchmarkStart(backend);
            status = solv.linearSolve(residual, assembler, disc, prec, out, it, backend);
            const bool usedReducedBasis = solv.state.RBcurrentdim > 0;
            linearSolverTime += SolutionBenchmarkStop(t0, backend);

            ArrayCopy(disc.common.cublasHandle, solv.sys.v, solv.sys.u, N, backend);
            alpha = one;

            // update the solution: u = u + alpha*x
            ArrayAXPY(disc.common.cublasHandle, solv.sys.u, solv.sys.x, alpha, N, backend);

            // compute both the residual vector and sol.udg
            auxiliary.restore();
            residual.evalResidual(solv.sys.r, solv.sys.u, backend);
            nrmr = PNORM(disc.common.cublasHandle, N, solv.sys.r, backend);
            checkResidual();

            // Retry from the saved auxiliary seed, not the failed trial's w.
            while (nrmr >= nrm0 && nrmr >= tol && nrmr != zero && alpha > minAlpha) {
                if (disc.common.mpiRank==0)
                    cout<<"Newton Iteration: "<<it<<", Alpha: "<<alpha
                        <<", Original Norm: "<<nrm0
                        <<", Updated Norm: "<<nrmr<<endl;

                dstype newAlpha = 0.5*alpha;
                alpha = newAlpha;
                ArrayAXPBY(solv.sys.u, solv.sys.v, solv.sys.x, one, alpha, N);

                t0 = SolutionBenchmarkStart(backend);
                auxiliary.restore();
                residual.evalResidual(solv.sys.r, solv.sys.u, backend);
                nrmr = PNORM(disc.common.cublasHandle, N, solv.sys.r, backend);
                checkResidual();
                residualEvalTime += SolutionBenchmarkStop(t0, backend);
            }

            // Rounded equality outside tolerance is stagnation, not progress.
            acceptedStep = (is_finite_bitwise(nrmr) && nrmr <= 1.0e6 &&
                    (nrmr == zero || nrmr < tol || nrmr < nrm0));
            if (acceptedStep)
                break;

            // Reject this direction and restore the base state before retrying.
            ArrayCopy(disc.common.cublasHandle, solv.sys.u, solv.sys.v, N, backend);
            t0 = SolutionBenchmarkStart(backend);
            auxiliary.restore();
            residual.evalResidual(solv.sys.r, solv.sys.u, backend);
            nrmr = PNORM(disc.common.cublasHandle, N, solv.sys.r, backend);
            checkResidual();
            residualEvalTime += SolutionBenchmarkStop(t0, backend);

            if (attempt + 1 < maxLinearAttempts) {
                if (usedReducedBasis) {
                    // An approximate recycled predictor must not prevent a cold
                    // solve from succeeding at the original FD resolution.
                    solv.state.RBcurrentdim = 0;
                    solv.state.RBremovedind = 0;
                    if (disc.common.mpiRank==0)
                        cout<<"Newton Iteration: "<<it
                            <<", rejected RB-assisted direction; retrying without RB."<<endl;
                } else {
                    disc.common.solverparams.matvecTol *= 0.1;
                    if (disc.common.mpiRank==0)
                        cout<<"Newton Iteration: "<<it
                            <<", rejected linear direction; retrying with matvecTol = "
                            <<disc.common.solverparams.matvecTol<<endl;
                }
            }
        }
        // A local retry must not permanently drive subsequent FD products into
        // roundoff. Keep the user-selected perturbation for the next iteration.
        disc.common.solverparams.matvecTol = configuredMatvecTol;

        if (acceptedStep && alpha != one)
            ArrayMultiplyScalar(disc.common.cublasHandle, solv.sys.x, alpha, N, backend);

        if (acceptedStep) auxiliary.commit();

        if (!acceptedStep) {
            saveAndExit("Newton line search failed. Save and exit.");
        }

        if (disc.common.mpiRank==0 && disc.common.outputparams.saveResNorm==1) {
            disc.common.timing[122] = it + 0.0;
            disc.common.timing[123] = nrmr;
            writearray(out, &disc.common.timing[120], 4);
        }

        if (disc.common.mpiRank==0)
            cout<<"Newton Iteration: "<<it<<",  Residual Norm: "<<nrmr<<endl;

#ifdef TIMING
        if ((disc.common.mpiRank==0) && (disc.common.spatialScheme == 0) && (disc.common.solverparams.preconditioner == 1)) {
            double ldgIterationTime = SolutionBenchmarkStop(ldgIterationStart, backend);
            cout << "==> LDG Newton Solver benchmark, iteration " << it << " (milliseconds)" << endl;
            cout << "    total time       : " << ldgIterationTime << endl;
            cout << "    ComputeLDGPreconditioner: " << ldgPreconditionerTime << endl;
            cout << "    LinearSolver/GMRES    : " << linearSolverTime << endl;
        }
#endif

        // update the reduced basis
        if ((status==0) && (disc.common.solverparams.RBdim > 0) &&
                alpha > std::sqrt(std::numeric_limits<dstype>::epsilon()))
            solv.updateRB(disc, prec, backend);

        // check convergence
        if (nrmr == zero || nrmr < tol) {
            return {true, true, it+1};
        }
    }

    return {false, is_finite_bitwise(nrmr), it};
}

template <class M>
SolveStatus CNonlinearSolver<M>::NewtonSolver(ofstream &out, Int N, Int spatialScheme, Int backend)
{
    EXASIM_PROFILE_SCOPE("nonlinear.newton");
    Int it = 0, maxit = disc.common.solverparams.nonlinearSolverMaxIter;
    dstype nrmr, nrm0, tol;
    tol = disc.common.solverparams.nonlinearSolverTol; // tolerance for the residual

    nrmr = PNORM(disc.common.cublasHandle, N, disc.common.couplingparams.ndofuhatinterface, solv.sys.u, backend);
//     if (disc.common.mpiProcs>1 && disc.common.spatialScheme==1) {
//       dstype nrm = PNORM(disc.common.cublasHandle, disc.common.components.ncu*disc.common.grid.npf*disc.common.couplingparams.ninterfacefaces, sys.u, backend);
//       nrmr = sqrt(nrmr*nrmr - 0.5*nrm*nrm);
//     }

    if (disc.common.mpiRank==0)
      cout<<"Newton Iteration: "<<it<<",  Solution Norm: "<<nrmr<<endl;                                                 

    if (disc.common.outputparams.debugMode==1) {
      writearray2file(disc.common.fileout + NumberToString(it) + "newton_uh.bin", disc.sol.uh, N, backend);
      writearray2file(disc.common.fileout + NumberToString(it) + "newton_udg.bin", disc.sol.udg, disc.common.grid.npe*disc.common.components.nc*disc.common.meshsizes.ne1, backend);
    }

    if (spatialScheme == 1) {

      ArrayCopy(disc.sol.uh, solv.sys.u, N);
      if (disc.common.components.ncq > 0) hdgGetQ(disc.sol.udg, disc.sol.uh, disc.sol, disc.res, disc.mesh, disc.tmp, disc.common, backend);
      if (disc.common.components.ncw > 0) GetW<M>(disc.sol.wdg, disc.sol, disc.tmp, disc.app, disc.common, backend);

      // compute the residual vector R = [Ru; Rh]
      assembler.hdgAssembleResidual(solv.sys.b, backend);

      nrmr = PNORM(disc.common.cublasHandle, N, disc.common.couplingparams.ndofuhatinterface, solv.sys.b, backend);     
      // cout<<"Rank = "<<disc.common.mpiRank<<", norm Rh = "<<NORM(disc.common.cublasHandle, N, solv.sys.b, backend)<<endl;
      // cout<<"Rank = "<<disc.common.mpiRank<<", norm Ru = "<<NORM(disc.common.cublasHandle, disc.common.grid.npe*disc.common.components.ncu*disc.common.meshsizes.ne1, disc.res.Ru, backend)<<endl;
      // if (IS_NAN(nrmr)) {
      //   for (int m=0; m<N; m++) {
      //     nrm0 = solv.sys.b[m];
      //     if (IS_NAN(nrm0))
      //       cout<<"Rank = "<<disc.common.mpiRank<<", m = "<<m<<", Rh[m] = "<<solv.sys.b[m]<<endl;
      //   }
      //   if (disc.common.mpiRank==0) cout<<"Rhat is nan"<<endl;
      //   printFirstNonFiniteFlat("sys.b", solv.sys.b, N, disc.common.mpiRank);
      // }
      nrmr += PNORM(disc.common.cublasHandle, disc.common.grid.npe*disc.common.components.ncu*disc.common.meshsizes.ne1, disc.res.Ru, backend);
      // nrmr += nrmru;
      // if (IS_NAN(nrmru)) {
      //   for (int m=0; m<disc.common.grid.npe*disc.common.components.ncu*disc.common.meshsizes.ne1; m++) {
      //     nrm0 = disc.res.Ru[m];
      //     if (IS_NAN(nrm0))
      //       cout<<"Rank = "<<disc.common.mpiRank<<", m = "<<m<<", Ru[m] = "<<disc.res.Ru[m]<<endl;
      //   }
      //   if (disc.common.mpiRank==0) cout<<"Ru is nan"<<endl;
      //   printFirstNonFiniteFlat("res.Ru", disc.res.Ru, disc.common.grid.npe*disc.common.components.ncu*disc.common.meshsizes.ne1, disc.common.mpiRank);
      // }
      if (disc.common.mpiRank==0)
        cout<<"Newton Iteration: "<<0<<",  Residual Norm: "<<nrmr<<endl;

      if ((nrmr > 1.0e6) || !is_finite_bitwise(nrmr)) {
        string filename = disc.common.fileout + "_np" + NumberToString(disc.common.mpiRank) + ".bin";
        writearray2file(filename, disc.sol.udg, disc.common.sizes.ndofudg1, backend);
        if (disc.common.components.ncw > 0) {
          string filename1 = disc.common.fileout + "_w_np" + NumberToString(disc.common.mpiRank) + ".bin";
          writearray2file(filename1, disc.sol.wdg, disc.common.grid.npe*disc.common.components.ncw*disc.common.meshsizes.ne1, backend);
        }
        writer.crashDump(backend);
        error("Residual norm exceeds 1e6 or is non-finite. Save and exit.");
      }
    }

    static const bool backtrackNonfinite = [] {
        const char* p = std::getenv("EXASIM_NEWTON_BACKTRACK_NONFINITE");
        return p != nullptr && std::string(p) == "1";
    }();
    static dstype* wdgSave = nullptr;
    static Int wdgSaveSize = 0;
    // Accumulated stage correction for EXASIM_RB_POLICY=stage (device, length N).
    const HdgRBPolicy rbPolicy = hdg_rb_policy();
    const bool rbStage = rbPolicy==HdgRBPolicy::Stage && spatialScheme==1 &&
                         disc.common.solverparams.RBdim > 0;
    static dstype* rbStageSum = nullptr;
    static Int rbStageSize = 0;
    if (rbStage) {
        if (rbStageSize != N) {
            if (rbStageSum != nullptr) TemplateFree(rbStageSum, backend);
            TemplateMalloc(&rbStageSum, N, backend);
            rbStageSize = N;
        }
        ArraySetValue(rbStageSum, zero, N);
    }
    // Optional GMRES schedule over the Newton iterations (NewtonGMRESfirst/NewtonGMRESgrowth);
    // the configured limit is restored on every return.
    const exasim::NewtonGmresCap gmresCap = exasim::NewtonGmresCap::make(
        disc.common.solverparams.newtonGmresFirst, disc.common.solverparams.newtonGmresGrowth);
    exasim::GmresLimitRestore gmresLimit(disc.common.solverparams.linearSolverMaxIter);
    // Optional per-update schedule (GMRES limit, preconditioner rebuild/reuse); see
    // newton_schedule.hpp. Inactive unless a spec or callback is registered.
    exasim::NewtonSchedule& schedule = exasim::newtonSchedule();
    const bool scheduled = spatialScheme == 1 && schedule.active();
    const dstype nrmStart = nrmr;
    struct ActionReset { int& a; ~ActionReset() { a = 0; } } actionReset{disc.common.preconditionerAction};

    // use PTC to solve the system: R(u) = 0
    for (it=0; it<maxit; it++) {

        if (gmresCap.enabled()) {
          disc.common.solverparams.linearSolverMaxIter = gmresCap.limit(gmresLimit.nominal, it);
          if (disc.common.mpiRank==0 && disc.common.solverparams.linearSolverMaxIter < gmresLimit.nominal)
            cout<<"Newton Iteration: "<<it+1<<",  GMRES iteration cap: "<<disc.common.solverparams.linearSolverMaxIter<<endl;
        }

        if (scheduled) {
          exasim::NewtonUpdateInfo info;
          info.step = disc.common.timestate.currentstep;
          info.stage = disc.common.timestate.currentstage;
          info.update = it;
          info.nominalMaxit = gmresLimit.nominal;
          info.residual0 = nrmStart;
          info.residual = nrmr;
          info.tolerance = tol;
          const exasim::NewtonUpdatePlan plan =
              schedule.plan(info, disc.common.solverparams.linearSolverMaxIter);
          disc.common.solverparams.linearSolverMaxIter = plan.gmresMaxit;
          disc.common.preconditionerAction = int(plan.preconditioner);
        }

        // solve the linear system:  J(u) x = -R(u)
        solv.linearSolve(residual, assembler, disc, prec, out, N, spatialScheme, it, backend);
        disc.common.preconditionerAction = 0;
        // Captured before the line search; GMRES alone sets these.
        const bool linearConverged = is_finite_bitwise(solv.state.linearSolverRelError) &&
            solv.state.linearSolverRelError <= std::min(0.1,
                disc.common.solverparams.linearSolverTol*solv.state.linearSolverTolFactor);
        {
          // A poor solve asks a reused composite Schwarz inverse (compositeasmreuse) to be
          // rebuilt at the next setup. Only a solve that used up a schedule-reduced budget is
          // exempt; a breakdown below the cap that misses the tolerance is poor.
          const auto& sp = disc.common.solverparams;
          const double tol = std::min(0.1, double(sp.linearSolverTol*solv.state.linearSolverTolFactor));
          const double relerr = solv.state.linearSolverRelError;
          disc.common.asmRefreshRequested = exasim::linearSolvePoor(is_finite_bitwise(relerr), relerr, tol,
              solv.state.linearSolverIter, sp.linearSolverMaxIter, gmresLimit.nominal);
        }

        // int npf = disc.common.grid.npf;
        // int nfe = disc.common.meshsizes.nfe;
        // print3darray(disc.res.Hi, npf, npf*nfe, disc.common.nfacerecv, "Hi", MPI_COMM_WORLD);
        // print2darray(solv.sys.x, npf, disc.common.meshsizes.nf, "uhat face", MPI_COMM_WORLD);
        // GetElementFaceNodes(disc.res.Rq, solv.sys.x, disc.mesh.elemcon, npf*nfe, disc.common.components.ncu, 0, disc.common.meshsizes.ne1, 2);
        // print3darray(&disc.res.Rq[npf*nfe*disc.common.meshsizes.ne0], npf, nfe, 4, "uhat element", MPI_COMM_WORLD);
        // printf("%d %d\n", disc.common.mpiRank, disc.common.meshsizes.ne0);

        solv.sys.alpha = 1.0;
        // Opt-in (EXASIM_NEWTON_BACKTRACK_NONFINITE=1): keep the pre-step w so a
        // rejected step can restore GetW's starting state before re-evaluating.
        const Int nwdg = disc.common.grid.npe*disc.common.components.ncw*disc.common.meshsizes.ne1;
        if (backtrackNonfinite && spatialScheme == 1 && nwdg > 0) {
          if (wdgSaveSize != nwdg) {
            if (wdgSave != nullptr) TemplateFree(wdgSave, backend);
            TemplateMalloc(&wdgSave, nwdg, backend);
            wdgSaveSize = nwdg;
          }
          ArrayCopy(wdgSave, disc.sol.wdg, nwdg);
        }
        // update the solution: u = u + alpha*x
        ArrayAXPY(disc.common.cublasHandle, solv.sys.u, solv.sys.x, solv.sys.alpha, N, backend);

        if (spatialScheme == 0) {
          // compute both the residual vector and sol.udg
          residual.evalResidual(solv.sys.r, solv.sys.u, backend);
          nrmr = PNORM(disc.common.cublasHandle, N, solv.sys.r, backend);
          if ((nrmr > 1.0e6) || !is_finite_bitwise(nrmr)) {
            string filename = disc.common.fileout + "_np" + NumberToString(disc.common.mpiRank) + ".bin";
            writearray2file(filename, disc.sol.udg, disc.common.sizes.ndofudg1, backend);
            if (disc.common.components.ncw > 0) {
              string filename1 = disc.common.fileout + "_w_np" + NumberToString(disc.common.mpiRank) + ".bin";
              writearray2file(filename1, disc.sol.wdg, disc.common.grid.npe*disc.common.components.ncw*disc.common.meshsizes.ne1, backend);
            }
            writer.crashDump(backend);
            error("Residual norm exceeds 1e6 or is non-finite. Save and exit.");
          }
        }
        else if (spatialScheme == 1) {
          ArrayCopy(disc.sol.uh, solv.sys.u, N);
          hdgGetDUDG(disc.res.Ru, disc.res.F, solv.sys.x, disc.res.Rq, disc.mesh, disc.common, backend);
          ArrayCopy(solv.sys.v, disc.res.Ru, disc.common.grid.npe*disc.common.components.ncu*disc.common.meshsizes.ne1);
          UpdateUDG(disc.sol.udg, disc.res.Ru, solv.sys.alpha, disc.common.grid.npe, disc.common.components.nc, disc.common.meshsizes.ne1, 0, disc.common.grid.npe, 0, disc.common.components.ncu, 0, disc.common.meshsizes.ne1);               

          if (disc.common.outputparams.debugMode==1) {
            writearray2file(disc.common.fileout + NumberToString(it+1) + "newton_x.bin", solv.sys.x, N, backend);
            writearray2file(disc.common.fileout + NumberToString(it+1) + "newton_u.bin", solv.sys.u, N, backend);
            writearray2file(disc.common.fileout + NumberToString(it+1) + "newton_uh.bin", disc.sol.uh, N, backend);
            writearray2file(disc.common.fileout + NumberToString(it+1) + "newton_udg.bin", disc.sol.udg, disc.common.grid.npe*disc.common.components.nc*disc.common.meshsizes.ne1, backend);
            error("stop for debugging...");
          }

          if (disc.common.components.ncq > 0) hdgGetQ(disc.sol.udg, disc.sol.uh, disc.sol, disc.res, disc.mesh, disc.tmp, disc.common, backend);
          if (disc.common.components.ncw > 0) GetW<M>(disc.sol.wdg, disc.sol, disc.tmp, disc.app, disc.common, backend);

          nrm0 = nrmr; // original norm
          // compute the updated residual norm |[Ru; Rh]|
          assembler.hdgAssembleResidual(solv.sys.b, backend);
          nrmr = PNORM(disc.common.cublasHandle, N, disc.common.couplingparams.ndofuhatinterface, solv.sys.b, backend); 
          nrmr += PNORM(disc.common.cublasHandle, disc.common.grid.npe*disc.common.components.ncu*disc.common.meshsizes.ne1, disc.res.Ru, backend);
          auto badNorm = [](dstype r) { return (r > 1.0e6) || !is_finite_bitwise(r); };
          auto crash = [&]() {
              string filename = disc.common.fileout + "_np" + NumberToString(disc.common.mpiRank) + ".bin";
              writearray2file(filename, disc.sol.udg, disc.common.sizes.ndofudg1, backend);
              if (disc.common.components.ncw > 0) {
                string filename1 = disc.common.fileout + "_w_np" + NumberToString(disc.common.mpiRank) + ".bin";
                writearray2file(filename1, disc.sol.wdg, disc.common.grid.npe*disc.common.components.ncw*disc.common.meshsizes.ne1, backend);
              }
              writer.crashDump(backend);
              error("Residual norm exceeds 1e6 or is non-finite. Save and exit.");
          };
          if (badNorm(nrmr) && !backtrackNonfinite) crash();

          // damped Newton loop to determine alpha. Default: halve while the norm
          // grew, down to alpha 0.1. Opt-in: also halve (down to 1/64) when the
          // updated residual is non-finite or exceeds 1e6, instead of aborting.
          auto needsDamping = [&]() {
            if (backtrackNonfinite && badNorm(nrmr)) return solv.sys.alpha > 1.0/64.0;
            return nrmr>nrm0 && solv.sys.alpha > 0.1;
          };
          while (needsDamping())
          {
            if (disc.common.mpiRank==0)
              printf("Newton Iteration: %d, Alpha: %g, Original Norm: %g,  Updated Norm: %g\n", it+1, solv.sys.alpha, nrm0, nrmr);
            solv.sys.alpha = solv.sys.alpha/2.0;
            ArrayAXPY(disc.common.cublasHandle, solv.sys.u, solv.sys.x, -solv.sys.alpha, N, backend);
            ArrayCopy(disc.sol.uh, solv.sys.u, N);
            UpdateUDG(disc.sol.udg, solv.sys.v, -solv.sys.alpha, disc.common.grid.npe, disc.common.components.nc, disc.common.meshsizes.ne1, 0, disc.common.grid.npe, 0, disc.common.components.ncu, 0, disc.common.meshsizes.ne1);             
            if (backtrackNonfinite && wdgSave != nullptr) ArrayCopy(disc.sol.wdg, wdgSave, nwdg);
            if (disc.common.components.ncq > 0) hdgGetQ(disc.sol.udg, disc.sol.uh, disc.sol, disc.res, disc.mesh, disc.tmp, disc.common, backend);
            if (disc.common.components.ncw > 0) GetW<M>(disc.sol.wdg, disc.sol, disc.tmp, disc.app, disc.common, backend);
            assembler.hdgAssembleResidual(solv.sys.b, backend);
            nrmr = PNORM(disc.common.cublasHandle, N, disc.common.couplingparams.ndofuhatinterface, solv.sys.b, backend);
            nrmr += PNORM(disc.common.cublasHandle, disc.common.grid.npe*disc.common.components.ncu*disc.common.meshsizes.ne1, disc.res.Ru, backend);
            if (badNorm(nrmr) && !backtrackNonfinite) crash();
          }
          if (badNorm(nrmr)) crash();
        }

        // update the reduced basis space
        ArrayMultiplyScalar(disc.common.cublasHandle, solv.sys.x, solv.sys.alpha, N, backend);

        if (disc.common.solverparams.RBdim > 0) {
          if (rbStage) {
            ArrayAXPY(disc.common.cublasHandle, rbStageSum, solv.sys.x, one, N, backend);
          }
          else if (rbPolicy != HdgRBPolicy::Converged || linearConverged) {
            solv.updateRB(disc, prec, N, backend);
          }
          else if (disc.common.mpiRank==0) {
            printf("RB update skipped: linear solve stopped above tolerance\n");
          }
        }

        if (disc.common.mpiRank==0)
          printf("Newton Iteration: %d, Alpha: %g, Original Norm: %g,  Updated Norm: %g\n", it+1, solv.sys.alpha, nrm0, nrmr);

        if (scheduled) {
          const auto& sp = disc.common.solverparams;
          schedule.finish(int(solv.state.linearSolverIter), double(solv.state.linearSolverRelError),
              is_finite_bitwise(solv.state.linearSolverRelError),
              std::min(0.1, double(sp.linearSolverTol*solv.state.linearSolverTolFactor)),
              double(solv.sys.alpha), double(nrmr), disc.common.mpiRank);
        }

        // check convergence
        if (nrmr < tol) {
          if (rbStage) {
            // updateRB stores sys.x; present the stage sum through it.
            std::swap(solv.sys.x, rbStageSum);
            solv.updateRB(disc, prec, N, backend);
            std::swap(solv.sys.x, rbStageSum);
            if (disc.common.mpiRank==0)
              printf("RB stage update: %d Newton corrections combined\n", it+1);
          }
          return {true, true, it+1};
        }
    }

    return {false, is_finite_bitwise(nrmr), it};
}


#endif
