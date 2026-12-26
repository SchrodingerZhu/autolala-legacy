// Vector outer product: i,j->ij   (vector_outer_product.c)
module attributes { "simulation.dims" = "ARRAY_0:64;ARRAY_1:64;ARRAY_2:64x64" } {
  func.func @kernel_vector_outer_product(%a: memref<64xf64>, %b: memref<64xf64>,
                                         %C: memref<64x64xf64>) {
    affine.for %i = 0 to 64 {
      affine.for %j = 0 to 64 {
        %ai = affine.load %a[%i] : memref<64xf64>
        %bj = affine.load %b[%j] : memref<64xf64>
        %p = arith.mulf %ai, %bj : f64
        affine.store %p, %C[%i, %j] : memref<64x64xf64>
      }
    }
    func.return
  }
}
