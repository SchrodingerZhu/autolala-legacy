// Tucker decomposition, stepwise mode contractions   (tucker_decomposition_pattern.c)
module attributes { "simulation.dims" = "ARRAY_0:16x16;ARRAY_1:16x16x16x16;ARRAY_2:16x16x16x16;ARRAY_3:16x16;ARRAY_4:16x16x16x16;ARRAY_5:16x16;ARRAY_6:16x16x16x16;ARRAY_7:16x16;ARRAY_8:16x16x16x16" } {
  func.func @kernel_tucker_decomposition_pattern_opt(
      %X: memref<16x16x16x16xf64>,
      %A: memref<16x16xf64>, %B: memref<16x16xf64>, %C: memref<16x16xf64>, %D: memref<16x16xf64>,
      %tmp1: memref<16x16x16x16xf64>, %tmp2: memref<16x16x16x16xf64>,
      %tmp3: memref<16x16x16x16xf64>, %Y: memref<16x16x16x16xf64>) {
    %c0 = arith.constant 0.0 : f64
    affine.for %loop_once = 0 to 1 {
      // Step 1: contract mode-i with A
      affine.for %a = 0 to 16 {
        affine.for %j = 0 to 16 {
          affine.for %k = 0 to 16 {
            affine.for %l = 0 to 16 {
              %s = affine.for %i = 0 to 16 iter_args(%acc = %c0) -> (f64) {
                %x = affine.load %A[%a, %i] : memref<16x16xf64>
                %y = affine.load %X[%i, %j, %k, %l] : memref<16x16x16x16xf64>
                %p = arith.mulf %x, %y : f64
                %n = arith.addf %acc, %p : f64
                affine.yield %n : f64
              }
              affine.store %s, %tmp1[%a, %j, %k, %l] : memref<16x16x16x16xf64>
            }
          }
        }
      }
      // Step 2: contract mode-j with B
      affine.for %a = 0 to 16 {
        affine.for %b = 0 to 16 {
          affine.for %k = 0 to 16 {
            affine.for %l = 0 to 16 {
              %s = affine.for %j = 0 to 16 iter_args(%acc = %c0) -> (f64) {
                %x = affine.load %B[%b, %j] : memref<16x16xf64>
                %y = affine.load %tmp1[%a, %j, %k, %l] : memref<16x16x16x16xf64>
                %p = arith.mulf %x, %y : f64
                %n = arith.addf %acc, %p : f64
                affine.yield %n : f64
              }
              affine.store %s, %tmp2[%a, %b, %k, %l] : memref<16x16x16x16xf64>
            }
          }
        }
      }
      // Step 3: contract mode-k with C
      affine.for %a = 0 to 16 {
        affine.for %b = 0 to 16 {
          affine.for %c = 0 to 16 {
            affine.for %l = 0 to 16 {
              %s = affine.for %k = 0 to 16 iter_args(%acc = %c0) -> (f64) {
                %x = affine.load %C[%c, %k] : memref<16x16xf64>
                %y = affine.load %tmp2[%a, %b, %k, %l] : memref<16x16x16x16xf64>
                %p = arith.mulf %x, %y : f64
                %n = arith.addf %acc, %p : f64
                affine.yield %n : f64
              }
              affine.store %s, %tmp3[%a, %b, %c, %l] : memref<16x16x16x16xf64>
            }
          }
        }
      }
      // Step 4: contract mode-l with D
      affine.for %a = 0 to 16 {
        affine.for %b = 0 to 16 {
          affine.for %c = 0 to 16 {
            affine.for %d = 0 to 16 {
              %s = affine.for %l = 0 to 16 iter_args(%acc = %c0) -> (f64) {
                %x = affine.load %D[%d, %l] : memref<16x16xf64>
                %y = affine.load %tmp3[%a, %b, %c, %l] : memref<16x16x16x16xf64>
                %p = arith.mulf %x, %y : f64
                %n = arith.addf %acc, %p : f64
                affine.yield %n : f64
              }
              affine.store %s, %Y[%a, %b, %c, %d] : memref<16x16x16x16xf64>
            }
          }
        }
      }
    }
    func.return
  }
}
