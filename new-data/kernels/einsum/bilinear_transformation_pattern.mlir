// Bilinear transformation: ik,klj,il->ij   (bilinear_transformation_pattern.c)
module attributes { "simulation.dims" = "ARRAY_0:64x64;ARRAY_1:64x64;ARRAY_2:64x64x64;ARRAY_3:64x64" } {
  func.func @kernel_bilinear_transformation_pattern(%A: memref<64x64xf64>,
                                                    %B: memref<64x64x64xf64>,
                                                    %C: memref<64x64xf64>,
                                                    %D: memref<64x64xf64>) {
    %c0 = arith.constant 0.0 : f64
    affine.for %loop_once = 0 to 1 {
      // Initialize output
      affine.for %i = 0 to 64 {
        affine.for %j = 0 to 64 {
          affine.store %c0, %D[%i, %j] : memref<64x64xf64>
        }
      }
      // D[i][j] = sum_k sum_l A[i][k] * B[k][l][j] * C[i][l]
      affine.for %i = 0 to 64 {
        affine.for %j = 0 to 64 {
          affine.store %c0, %D[%i, %j] : memref<64x64xf64>
          affine.for %k = 0 to 64 {
            affine.for %l = 0 to 64 {
              %a = affine.load %A[%i, %k] : memref<64x64xf64>
              %b = affine.load %B[%k, %l, %j] : memref<64x64x64xf64>
              %c = affine.load %C[%i, %l] : memref<64x64xf64>
              %d = affine.load %D[%i, %j] : memref<64x64xf64>
              %p1 = arith.mulf %a, %b : f64
              %p2 = arith.mulf %p1, %c : f64
              %s = arith.addf %d, %p2 : f64
              affine.store %s, %D[%i, %j] : memref<64x64xf64>
            }
          }
        }
      }
    }
    func.return
  }
}
