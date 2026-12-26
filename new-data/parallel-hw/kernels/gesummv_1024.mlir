// const_gesummv.mlir with N scaled from 256 to 1024 so that 32 threads get 32 rows each.
module 
 attributes { "simulation.dims" = "ARRAY_0:1024;ARRAY_1:1024;ARRAY_2:1024x1024;ARRAY_3:1024;ARRAY_4:1024x1024" }
{
  func.func @kernel_gesummv( %A: memref<1024x1024xf64>,
                            %B: memref<1024x1024xf64>,
                            %tmp: memref<1024xf64>,
                            %x: memref<1024xf64>,
                            %y: memref<1024xf64>) {
    %c0_f64 = arith.constant 0.0 : f64
    %alpha = arith.constant 1.0 : f64
    %beta = arith.constant 1.0 : f64
    affine.for %i = 0 to 1024 {
      // Initialize tmp[i] = 0.0 and y[i] = 0.0
      affine.store %c0_f64, %tmp[%i] : memref<1024xf64>
      affine.store %c0_f64, %y[%i] : memref<1024xf64>
      
      // Inner loop: compute tmp[i] and y[i] accumulations
      affine.for %j = 0 to 1024 {
        // tmp[i] = A[i][j] * x[j] + tmp[i]
        %0 = affine.load %tmp[%i] : memref<1024xf64>
        %1 = affine.load %A[%i, %j] : memref<1024x1024xf64>
        %2 = affine.load %x[%j] : memref<1024xf64>
        %3 = arith.mulf %1, %2 : f64
        %4 = arith.addf %3, %0 : f64
        affine.store %4, %tmp[%i] : memref<1024xf64>
        
        // y[i] = B[i][j] * x[j] + y[i]
        %5 = affine.load %y[%i] : memref<1024xf64>
        %6 = affine.load %B[%i, %j] : memref<1024x1024xf64>
        %7 = affine.load %x[%j] : memref<1024xf64>
        %8 = arith.mulf %6, %7 : f64
        %9 = arith.addf %8, %5 : f64
        affine.store %9, %y[%i] : memref<1024xf64>
      }
      
      // Final computation: y[i] = alpha * tmp[i] + beta * y[i]
      %10 = affine.load %tmp[%i] : memref<1024xf64>
      %11 = affine.load %y[%i] : memref<1024xf64>
      %12 = arith.mulf %alpha, %10 : f64
      %13 = arith.mulf %beta, %11 : f64
      %14 = arith.addf %12, %13 : f64
      affine.store %14, %y[%i] : memref<1024xf64>
    }
     { slap.extract }
    return
  }
}
