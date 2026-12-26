// 2x3 tensor network contraction, stepwise   (tensor_network_2x3_pattern.c)
module attributes { "simulation.dims" = "ARRAY_0:64x64;ARRAY_1:64x64;ARRAY_2:64x64;ARRAY_3:64x64x64;ARRAY_4:64x64x64;ARRAY_5:64x64;ARRAY_6:64x64x64;ARRAY_7:64x64;ARRAY_8:64x64x64;ARRAY_9:64x64x64;ARRAY_10:64x64;ARRAY_11:1" } {
  func.func @kernel_tensor_network_2x3_pattern_opt(
      %A: memref<64x64xf64>, %B: memref<64x64x64xf64>, %C: memref<64x64xf64>,
      %D: memref<64x64xf64>, %E: memref<64x64x64xf64>, %F: memref<64x64xf64>,
      %CF: memref<64x64xf64>, %ECF: memref<64x64x64xf64>, %DECF: memref<64x64x64xf64>,
      %ADECF: memref<64x64x64xf64>, %BMerged: memref<64x64xf64>, %result: memref<1xf64>) {
    %c0 = arith.constant 0.0 : f64
    affine.for %loop_once = 0 to 1 {
      // Step 1: CF[n,l] = sum_o F[n,o]*C[l,o]
      affine.for %n = 0 to 64 {
        affine.for %l = 0 to 64 {
          %s = affine.for %o = 0 to 64 iter_args(%acc = %c0) -> (f64) {
            %x = affine.load %F[%n, %o] : memref<64x64xf64>
            %y = affine.load %C[%l, %o] : memref<64x64xf64>
            %p = arith.mulf %x, %y : f64
            %nn = arith.addf %acc, %p : f64
            affine.yield %nn : f64
          }
          affine.store %s, %CF[%n, %l] : memref<64x64xf64>
        }
      }
      // Step 2: ECF[k,m,l] = sum_n E[k,m,n]*CF[n,l]
      affine.for %k = 0 to 64 {
        affine.for %m = 0 to 64 {
          affine.for %l = 0 to 64 {
            %s = affine.for %n = 0 to 64 iter_args(%acc = %c0) -> (f64) {
              %x = affine.load %E[%k, %m, %n] : memref<64x64x64xf64>
              %y = affine.load %CF[%n, %l] : memref<64x64xf64>
              %p = arith.mulf %x, %y : f64
              %nn = arith.addf %acc, %p : f64
              affine.yield %nn : f64
            }
            affine.store %s, %ECF[%k, %m, %l] : memref<64x64x64xf64>
          }
        }
      }
      // Step 3: DECF[j,m,l] = sum_k D[j,k]*ECF[k,m,l]
      affine.for %j = 0 to 64 {
        affine.for %m = 0 to 64 {
          affine.for %l = 0 to 64 {
            %s = affine.for %k = 0 to 64 iter_args(%acc = %c0) -> (f64) {
              %x = affine.load %D[%j, %k] : memref<64x64xf64>
              %y = affine.load %ECF[%k, %m, %l] : memref<64x64x64xf64>
              %p = arith.mulf %x, %y : f64
              %nn = arith.addf %acc, %p : f64
              affine.yield %nn : f64
            }
            affine.store %s, %DECF[%j, %m, %l] : memref<64x64x64xf64>
          }
        }
      }
      // Step 4: ADECF[i,m,l] = sum_j A[i,j]*DECF[j,m,l]
      affine.for %i = 0 to 64 {
        affine.for %m = 0 to 64 {
          affine.for %l = 0 to 64 {
            %s = affine.for %j = 0 to 64 iter_args(%acc = %c0) -> (f64) {
              %x = affine.load %A[%i, %j] : memref<64x64xf64>
              %y = affine.load %DECF[%j, %m, %l] : memref<64x64x64xf64>
              %p = arith.mulf %x, %y : f64
              %nn = arith.addf %acc, %p : f64
              affine.yield %nn : f64
            }
            affine.store %s, %ADECF[%i, %m, %l] : memref<64x64x64xf64>
          }
        }
      }
      // Step 5: BMerged[m,l] = sum_i B[i,m,l]*ADECF[i,m,l]
      affine.for %m = 0 to 64 {
        affine.for %l = 0 to 64 {
          %s = affine.for %i = 0 to 64 iter_args(%acc = %c0) -> (f64) {
            %x = affine.load %B[%i, %m, %l] : memref<64x64x64xf64>
            %y = affine.load %ADECF[%i, %m, %l] : memref<64x64x64xf64>
            %p = arith.mulf %x, %y : f64
            %nn = arith.addf %acc, %p : f64
            affine.yield %nn : f64
          }
          affine.store %s, %BMerged[%m, %l] : memref<64x64xf64>
        }
      }
      // Step 6: final scalar
      %total = affine.for %m = 0 to 64 iter_args(%acc = %c0) -> (f64) {
        %inner = affine.for %l = 0 to 64 iter_args(%acc2 = %acc) -> (f64) {
          %x = affine.load %BMerged[%m, %l] : memref<64x64xf64>
          %nn = arith.addf %acc2, %x : f64
          affine.yield %nn : f64
        }
        affine.yield %inner : f64
      }
      affine.store %total, %result[0] : memref<1xf64>
    }
    func.return
  }
}
