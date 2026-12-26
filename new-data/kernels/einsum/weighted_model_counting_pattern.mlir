// Weighted model counting, optimized   (weighted_model_counting_pattern.c)
module attributes { "simulation.dims" = "ARRAY_0:64;ARRAY_1:64;ARRAY_2:64x64;ARRAY_3:64x64;ARRAY_4:64x64x64;ARRAY_5:64;ARRAY_6:64x64;ARRAY_7:64;ARRAY_8:64;ARRAY_9:64x64;ARRAY_10:64x64;ARRAY_11:64x64;ARRAY_12:64x64;ARRAY_13:1" } {
  func.func @kernel_weighted_model_counting_pattern_opt(
      %b: memref<64xf64>, %c: memref<64xf64>, %d: memref<64xf64>, %e: memref<64xf64>, %f: memref<64xf64>,
      %ef: memref<64x64xf64>, %eg: memref<64x64xf64>, %bc: memref<64x64xf64>,
      %cdc: memref<64x64x64xf64>,
      %tmp_bc: memref<64x64xf64>, %tmp_cd: memref<64x64xf64>,
      %tmp_ef: memref<64x64xf64>, %tmp_eg: memref<64x64xf64>,
      %result: memref<1xf64>) {
    %c0 = arith.constant 0.0 : f64
    affine.for %loop_once = 0 to 1 {
      // 1. Combine unary b,c with pair bc
      affine.for %bi = 0 to 64 {
        affine.for %ci = 0 to 64 {
          %x = affine.load %b[%bi] : memref<64xf64>
          %y = affine.load %c[%ci] : memref<64xf64>
          %z = affine.load %bc[%bi, %ci] : memref<64x64xf64>
          %p1 = arith.mulf %x, %y : f64
          %p2 = arith.mulf %p1, %z : f64
          affine.store %p2, %tmp_bc[%bi, %ci] : memref<64x64xf64>
        }
      }
      // 2. Precompute c-d correlations
      affine.for %ci = 0 to 64 {
        affine.for %di = 0 to 64 {
          %s = affine.for %c2 = 0 to 64 iter_args(%acc = %c0) -> (f64) {
            %x = affine.load %cdc[%ci, %di, %c2] : memref<64x64x64xf64>
            %y = affine.load %c[%c2] : memref<64xf64>
            %p = arith.mulf %x, %y : f64
            %n = arith.addf %acc, %p : f64
            affine.yield %n : f64
          }
          %dd = affine.load %d[%di] : memref<64xf64>
          %v = arith.mulf %s, %dd : f64
          affine.store %v, %tmp_cd[%ci, %di] : memref<64x64xf64>
        }
      }
      // 3. Combine e,f,g with ef,eg
      affine.for %ei = 0 to 64 {
        affine.for %fi = 0 to 64 {
          %x = affine.load %e[%ei] : memref<64xf64>
          %y = affine.load %f[%fi] : memref<64xf64>
          %z = affine.load %ef[%ei, %fi] : memref<64x64xf64>
          %p1 = arith.mulf %x, %y : f64
          %p2 = arith.mulf %p1, %z : f64
          affine.store %p2, %tmp_ef[%ei, %fi] : memref<64x64xf64>
        }
      }
      affine.for %ei = 0 to 64 {
        affine.for %gi = 0 to 64 {
          %x = affine.load %e[%ei] : memref<64xf64>
          %z = affine.load %eg[%ei, %gi] : memref<64x64xf64>
          %p = arith.mulf %x, %z : f64
          affine.store %p, %tmp_eg[%ei, %gi] : memref<64x64xf64>
        }
      }
      // 4. Accumulate partial sums (register accumulators)
      %sum_bc_cd = affine.for %bi = 0 to 64 iter_args(%acc0 = %c0) -> (f64) {
        %s1 = affine.for %ci = 0 to 64 iter_args(%acc1 = %acc0) -> (f64) {
          %s2 = affine.for %di = 0 to 64 iter_args(%acc2 = %acc1) -> (f64) {
            %x = affine.load %tmp_bc[%bi, %ci] : memref<64x64xf64>
            %y = affine.load %tmp_cd[%ci, %di] : memref<64x64xf64>
            %p = arith.mulf %x, %y : f64
            %n = arith.addf %acc2, %p : f64
            affine.yield %n : f64
          }
          affine.yield %s2 : f64
        }
        affine.yield %s1 : f64
      }
      %sum_ef_eg = affine.for %ei = 0 to 64 iter_args(%acc = %c0) -> (f64) {
        %s1 = affine.for %fi = 0 to 64 iter_args(%a1 = %c0) -> (f64) {
          %x = affine.load %tmp_ef[%ei, %fi] : memref<64x64xf64>
          %n = arith.addf %a1, %x : f64
          affine.yield %n : f64
        }
        %s2 = affine.for %gi = 0 to 64 iter_args(%a2 = %c0) -> (f64) {
          %x = affine.load %tmp_eg[%ei, %gi] : memref<64x64xf64>
          %n = arith.addf %a2, %x : f64
          affine.yield %n : f64
        }
        %p = arith.mulf %s1, %s2 : f64
        %n = arith.addf %acc, %p : f64
        affine.yield %n : f64
      }
      // 5. Final contraction
      %r = arith.mulf %sum_bc_cd, %sum_ef_eg : f64
      affine.store %r, %result[0] : memref<1xf64>
    }
    func.return
  }
}
