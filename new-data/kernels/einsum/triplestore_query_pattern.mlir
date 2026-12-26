// Triplestore query: ij,i,jk->k   (triplestore_query_pattern.c)
module attributes { "simulation.dims" = "ARRAY_0:64;ARRAY_1:64x64;ARRAY_2:64;ARRAY_3:64x64" } {
  func.func @kernel_triplestore_query_pattern(%A: memref<64x64xf64>, %B: memref<64xf64>,
                                              %C: memref<64x64xf64>, %D: memref<64xf64>) {
    %c0 = arith.constant 0.0 : f64
    affine.for %loop_once = 0 to 1 {
      affine.for %k = 0 to 64 {
        affine.store %c0, %D[%k] : memref<64xf64>
      }
      affine.for %k = 0 to 64 {
        affine.store %c0, %D[%k] : memref<64xf64>
        affine.for %i = 0 to 64 {
          affine.for %j = 0 to 64 {
            %a = affine.load %A[%i, %j] : memref<64x64xf64>
            %b = affine.load %B[%i] : memref<64xf64>
            %c = affine.load %C[%j, %k] : memref<64x64xf64>
            %d = affine.load %D[%k] : memref<64xf64>
            %p1 = arith.mulf %a, %b : f64
            %p2 = arith.mulf %p1, %c : f64
            %s = arith.addf %d, %p2 : f64
            affine.store %s, %D[%k] : memref<64xf64>
          }
        }
      }
    }
    func.return
  }
}
