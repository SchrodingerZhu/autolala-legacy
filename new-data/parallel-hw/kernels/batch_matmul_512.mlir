// Batch matrix multiplication: bik,bkj->bij   (analyzer/misc/einsum/constant_global/batch_matmul.c)
module attributes { "simulation.dims" = "ARRAY_0:512x64x64;ARRAY_1:512x64x64;ARRAY_2:512x64x64" } {
  func.func @kernel_batch_matmul(%A: memref<512x64x64xf64>,
                                 %B: memref<512x64x64xf64>,
                                 %C: memref<512x64x64xf64>) {
    %c0 = arith.constant 0.0 : f64
    affine.for %b = 0 to 512 {
      affine.for %i = 0 to 64 {
        affine.for %j = 0 to 64 {
          affine.store %c0, %C[%b, %i, %j] : memref<512x64x64xf64>
          affine.for %k = 0 to 64 {
            %a = affine.load %A[%b, %i, %k] : memref<512x64x64xf64>
            %bb = affine.load %B[%b, %k, %j] : memref<512x64x64xf64>
            %c = affine.load %C[%b, %i, %j] : memref<512x64x64xf64>
            %p = arith.mulf %a, %bb : f64
            %s = arith.addf %c, %p : f64
            affine.store %s, %C[%b, %i, %j] : memref<512x64x64xf64>
          }
        }
      }
    }
    func.return
  }
}
