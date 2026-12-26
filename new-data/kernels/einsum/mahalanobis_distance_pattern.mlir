// Mahalanobis distance: i,ij,j->   (mahalanobis_distance_pattern.c); `result` is a volatile scalar
module attributes { "simulation.dims" = "ARRAY_0:1;ARRAY_1:64;ARRAY_2:64x64;ARRAY_3:64" } {
  func.func @kernel_mahalanobis_distance_pattern(%x: memref<64xf64>,
                                                 %S_inv: memref<64x64xf64>,
                                                 %y: memref<64xf64>,
                                                 %result: memref<1xf64>) {
    %c0 = arith.constant 0.0 : f64
    affine.for %loop_once = 0 to 1 {
      affine.store %c0, %result[0] : memref<1xf64>
      affine.for %i = 0 to 64 {
        affine.for %j = 0 to 64 {
          %xi = affine.load %x[%i] : memref<64xf64>
          %sij = affine.load %S_inv[%i, %j] : memref<64x64xf64>
          %yj = affine.load %y[%j] : memref<64xf64>
          %r = affine.load %result[0] : memref<1xf64>
          %p1 = arith.mulf %xi, %sij : f64
          %p2 = arith.mulf %p1, %yj : f64
          %s = arith.addf %r, %p2 : f64
          affine.store %s, %result[0] : memref<1xf64>
        }
      }
    }
    func.return
  }
}
