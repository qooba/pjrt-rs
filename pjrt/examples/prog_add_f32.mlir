module @jit_add attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<128x768xf32>, %arg1: tensor<128x768xf32>) -> (tensor<128x768xf32>) {
    %0 = stablehlo.add %arg0, %arg1 : tensor<128x768xf32>
    return %0 : tensor<128x768xf32>
  }
}
