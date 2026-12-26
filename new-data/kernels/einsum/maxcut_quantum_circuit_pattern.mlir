// MaxCut quantum-circuit contraction, stepwise   (maxcut_quantum_circuit_pattern.c)
// Register accumulators (`DATA_TYPE s`) are iter_args; `result` is a volatile scalar.
module attributes { "simulation.dims" = "ARRAY_0:64;ARRAY_1:64x64;ARRAY_2:64;ARRAY_3:64;ARRAY_4:64x64;ARRAY_5:64;ARRAY_6:64;ARRAY_7:64x64;ARRAY_8:64;ARRAY_9:64x64x64x64;ARRAY_10:64x64;ARRAY_11:64x64x64x64;ARRAY_12:64x64;ARRAY_13:64x64x64x64;ARRAY_14:64x64;ARRAY_15:1;ARRAY_16:64;ARRAY_17:64;ARRAY_18:64" } {
  func.func @kernel_maxcut_quantum_circuit_pattern(
      %a: memref<64xf64>, %b: memref<64xf64>, %c: memref<64xf64>,
      %da: memref<64x64xf64>, %eb: memref<64x64xf64>, %fc: memref<64x64xf64>,
      %ghde: memref<64x64x64x64xf64>, %ijgf: memref<64x64x64x64xf64>, %klhj: memref<64x64x64x64xf64>,
      %i_vec: memref<64xf64>, %k_vec: memref<64xf64>, %l_vec: memref<64xf64>,
      %tmp_da: memref<64xf64>, %tmp_eb: memref<64xf64>, %tmp_fc: memref<64xf64>,
      %tmp_gh: memref<64x64xf64>, %tmp_ij: memref<64x64xf64>, %tmp_kl: memref<64x64xf64>,
      %result: memref<1xf64>) {
    %c0 = arith.constant 0.0 : f64
    affine.for %loop_once = 0 to 1 {
      // step 1: combine 1D + 2D
      affine.for %d = 0 to 64 {
        %s = affine.for %ai = 0 to 64 iter_args(%acc = %c0) -> (f64) {
          %x = affine.load %a[%ai] : memref<64xf64>
          %y = affine.load %da[%d, %ai] : memref<64x64xf64>
          %p = arith.mulf %x, %y : f64
          %n = arith.addf %acc, %p : f64
          affine.yield %n : f64
        }
        affine.store %s, %tmp_da[%d] : memref<64xf64>
      }
      affine.for %e = 0 to 64 {
        %s = affine.for %bi = 0 to 64 iter_args(%acc = %c0) -> (f64) {
          %x = affine.load %b[%bi] : memref<64xf64>
          %y = affine.load %eb[%e, %bi] : memref<64x64xf64>
          %p = arith.mulf %x, %y : f64
          %n = arith.addf %acc, %p : f64
          affine.yield %n : f64
        }
        affine.store %s, %tmp_eb[%e] : memref<64xf64>
      }
      affine.for %f = 0 to 64 {
        %s = affine.for %ci = 0 to 64 iter_args(%acc = %c0) -> (f64) {
          %x = affine.load %c[%ci] : memref<64xf64>
          %y = affine.load %fc[%f, %ci] : memref<64x64xf64>
          %p = arith.mulf %x, %y : f64
          %n = arith.addf %acc, %p : f64
          affine.yield %n : f64
        }
        affine.store %s, %tmp_fc[%f] : memref<64xf64>
      }
      // step 2: contract ghde with reduced da, eb
      affine.for %g = 0 to 64 {
        affine.for %h = 0 to 64 {
          %s = affine.for %d = 0 to 64 iter_args(%acc = %c0) -> (f64) {
            %inner = affine.for %e = 0 to 64 iter_args(%acc2 = %acc) -> (f64) {
              %t = affine.load %ghde[%g, %h, %d, %e] : memref<64x64x64x64xf64>
              %x = affine.load %tmp_da[%d] : memref<64xf64>
              %y = affine.load %tmp_eb[%e] : memref<64xf64>
              %p1 = arith.mulf %t, %x : f64
              %p2 = arith.mulf %p1, %y : f64
              %n = arith.addf %acc2, %p2 : f64
              affine.yield %n : f64
            }
            affine.yield %inner : f64
          }
          affine.store %s, %tmp_gh[%g, %h] : memref<64x64xf64>
        }
      }
      // step 3: contract ijgf with tmp_gh and tmp_fc
      affine.for %ii = 0 to 64 {
        affine.for %jj = 0 to 64 {
          %s = affine.for %g = 0 to 64 iter_args(%acc = %c0) -> (f64) {
            %inner = affine.for %f = 0 to 64 iter_args(%acc2 = %acc) -> (f64) {
              %t = affine.load %ijgf[%ii, %jj, %g, %f] : memref<64x64x64x64xf64>
              %x = affine.load %tmp_gh[%g, %jj] : memref<64x64xf64>
              %y = affine.load %tmp_fc[%f] : memref<64xf64>
              %p1 = arith.mulf %t, %x : f64
              %p2 = arith.mulf %p1, %y : f64
              %n = arith.addf %acc2, %p2 : f64
              affine.yield %n : f64
            }
            affine.yield %inner : f64
          }
          affine.store %s, %tmp_ij[%ii, %jj] : memref<64x64xf64>
        }
      }
      // step 4: contract klhj
      affine.for %kk = 0 to 64 {
        affine.for %ll = 0 to 64 {
          %s = affine.for %h = 0 to 64 iter_args(%acc = %c0) -> (f64) {
            %inner = affine.for %j = 0 to 64 iter_args(%acc2 = %acc) -> (f64) {
              %t = affine.load %klhj[%kk, %ll, %h, %j] : memref<64x64x64x64xf64>
              %n = arith.addf %acc2, %t : f64
              affine.yield %n : f64
            }
            affine.yield %inner : f64
          }
          affine.store %s, %tmp_kl[%kk, %ll] : memref<64x64xf64>
        }
      }
      // step 5: final scalar contraction into the volatile result
      affine.store %c0, %result[0] : memref<1xf64>
      affine.for %ii = 0 to 64 {
        affine.for %jj = 0 to 64 {
          affine.for %kk = 0 to 64 {
            affine.for %ll = 0 to 64 {
              %x1 = affine.load %tmp_ij[%ii, %jj] : memref<64x64xf64>
              %x2 = affine.load %tmp_kl[%kk, %ll] : memref<64x64xf64>
              %x3 = affine.load %i_vec[%ii] : memref<64xf64>
              %x4 = affine.load %k_vec[%kk] : memref<64xf64>
              %x5 = affine.load %l_vec[%ll] : memref<64xf64>
              %r = affine.load %result[0] : memref<1xf64>
              %p1 = arith.mulf %x1, %x2 : f64
              %p2 = arith.mulf %p1, %x3 : f64
              %p3 = arith.mulf %p2, %x4 : f64
              %p4 = arith.mulf %p3, %x5 : f64
              %n = arith.addf %r, %p4 : f64
              affine.store %n, %result[0] : memref<1xf64>
            }
          }
        }
      }
    }
    func.return
  }
}
