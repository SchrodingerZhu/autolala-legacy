module attributes { "simulation.dims" = "ARRAY_0:400;ARRAY_1:400;ARRAY_2:400" } {
    func.func @kernel_durbin(%r: memref<?xf64>, %y: memref<?xf64>, %z: memref<?xf64>) {
        affine.for %loop_once = 0 to 1 {
            %c0 = arith.constant 0.0 : f64
            %v1 = affine.load %r[0] : memref<?xf64>
            affine.store %c0, %y[0] : memref<?xf64>
            %v2 = affine.load %r[0] : memref<?xf64>
            affine.for %k = 1 to 400 {
                affine.for %i = 0 to affine_map<(d0) -> (d0)>(%k) {
                    %v3 = affine.load %r[%k - %i - 1] : memref<?xf64>
                    %v4 = affine.load %y[%i] : memref<?xf64>
                }
                %v5 = affine.load %r[%k] : memref<?xf64>
                affine.for %i = 0 to affine_map<(d0) -> (d0)>(%k) {
                    %v6 = affine.load %y[%i] : memref<?xf64>
                    %v7 = affine.load %y[%k - %i - 1] : memref<?xf64>
                    affine.store %c0, %z[%i] : memref<?xf64>
                }
                affine.for %i = 0 to affine_map<(d0) -> (d0)>(%k) {
                    %v8 = affine.load %z[%i] : memref<?xf64>
                    affine.store %c0, %y[%i] : memref<?xf64>
                }
                affine.store %c0, %y[%k] : memref<?xf64>
            }
        }
        return
    }
}
