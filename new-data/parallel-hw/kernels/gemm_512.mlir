module attributes { "simulation.dims" = "ARRAY_0:512x512;ARRAY_1:512x512;ARRAY_2:512x512" }{
  func.func @kernel_gemm(%C: memref<512x512xf32>, 
                         %A: memref<512x512xf32>, 
                         %B: memref<512x512xf32>) {
    %alpha = arith.constant 1.0 : f32
    %beta = arith.constant 1.0 : f32
    // Main computation: C := alpha*A*B + beta*C
    affine.for %i = 0 to 512 {
      
      // First inner loop: C[i][j] *= beta
      affine.for %j = 0 to 512 {
        %0 = affine.load %C[%i, %j] : memref<512x512xf32>
        %1 = arith.mulf %0, %beta : f32
        affine.store %1, %C[%i, %j] : memref<512x512xf32>
      }
      
      // Second inner loop nest: C[i][j] += alpha * A[i][k] * B[k][j]
      affine.for %k = 0 to 512 {
        affine.for %j = 0 to 512 {
          %2 = affine.load %C[%i, %j] : memref<512x512xf32>
          %3 = affine.load %A[%i, %k] : memref<512x512xf32>
          %4 = affine.load %B[%k, %j] : memref<512x512xf32>
          %5 = arith.mulf %alpha, %3 : f32
          %6 = arith.mulf %5, %4 : f32
          %7 = arith.addf %2, %6 : f32
          affine.store %7, %C[%i, %j] : memref<512x512xf32>
        }
      }
    }
     { slap.extract }
    return
  }
}
