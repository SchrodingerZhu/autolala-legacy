// Matrix chain multiplication: ik,kl,lm,mn,nj->ij   (matrix_chain_5.c)
module attributes { "simulation.dims" = "ARRAY_0:64x64;ARRAY_1:64x64;ARRAY_2:64x64;ARRAY_3:64x64;ARRAY_4:64x64;ARRAY_5:64x64;ARRAY_6:64x64;ARRAY_7:64x64;ARRAY_8:64x64" } {
  func.func @kernel_matrix_chain_5(%A: memref<64x64xf64>, %B: memref<64x64xf64>,
                                   %C: memref<64x64xf64>, %D: memref<64x64xf64>,
                                   %E: memref<64x64xf64>, %result: memref<64x64xf64>,
                                   %tmp1: memref<64x64xf64>, %tmp2: memref<64x64xf64>,
                                   %tmp3: memref<64x64xf64>) {
    %c0 = arith.constant 0.0 : f64
    affine.for %loop_once = 0 to 1 {
      // tmp1 := A * B
      affine.for %i = 0 to 64 {
        affine.for %l = 0 to 64 {
          affine.store %c0, %tmp1[%i, %l] : memref<64x64xf64>
          affine.for %k = 0 to 64 {
            %a = affine.load %A[%i, %k] : memref<64x64xf64>
            %b = affine.load %B[%k, %l] : memref<64x64xf64>
            %t = affine.load %tmp1[%i, %l] : memref<64x64xf64>
            %p = arith.mulf %a, %b : f64
            %s = arith.addf %t, %p : f64
            affine.store %s, %tmp1[%i, %l] : memref<64x64xf64>
          }
        }
      }
      // tmp2 := tmp1 * C
      affine.for %i = 0 to 64 {
        affine.for %m = 0 to 64 {
          affine.store %c0, %tmp2[%i, %m] : memref<64x64xf64>
          affine.for %l = 0 to 64 {
            %a = affine.load %tmp1[%i, %l] : memref<64x64xf64>
            %b = affine.load %C[%l, %m] : memref<64x64xf64>
            %t = affine.load %tmp2[%i, %m] : memref<64x64xf64>
            %p = arith.mulf %a, %b : f64
            %s = arith.addf %t, %p : f64
            affine.store %s, %tmp2[%i, %m] : memref<64x64xf64>
          }
        }
      }
      // tmp3 := tmp2 * D
      affine.for %i = 0 to 64 {
        affine.for %n = 0 to 64 {
          affine.store %c0, %tmp3[%i, %n] : memref<64x64xf64>
          affine.for %m = 0 to 64 {
            %a = affine.load %tmp2[%i, %m] : memref<64x64xf64>
            %b = affine.load %D[%m, %n] : memref<64x64xf64>
            %t = affine.load %tmp3[%i, %n] : memref<64x64xf64>
            %p = arith.mulf %a, %b : f64
            %s = arith.addf %t, %p : f64
            affine.store %s, %tmp3[%i, %n] : memref<64x64xf64>
          }
        }
      }
      // result := tmp3 * E
      affine.for %i = 0 to 64 {
        affine.for %j = 0 to 64 {
          affine.store %c0, %result[%i, %j] : memref<64x64xf64>
          affine.for %n = 0 to 64 {
            %a = affine.load %tmp3[%i, %n] : memref<64x64xf64>
            %b = affine.load %E[%n, %j] : memref<64x64xf64>
            %t = affine.load %result[%i, %j] : memref<64x64xf64>
            %p = arith.mulf %a, %b : f64
            %s = arith.addf %t, %p : f64
            affine.store %s, %result[%i, %j] : memref<64x64xf64>
          }
        }
      }
    }
    func.return
  }
}
