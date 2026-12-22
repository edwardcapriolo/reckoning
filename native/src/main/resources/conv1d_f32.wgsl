struct Params {
    batch: u32,
    input_channels: u32,
    input_length: u32,
    output_channels: u32,
    output_length: u32,
    kernel: u32,
    stride: u32,
    padding: i32,
    dilation: u32,
    groups: u32,
    has_bias: u32,
    _reserved0: u32,
    _reserved1: u32,
    _reserved2: u32,
    _reserved3: u32,
    _reserved4: u32,
};

@group(0) @binding(0) var<storage, read> input_values: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> unused_weights2: array<f32>;
@group(0) @binding(4) var<storage, read_write> output_values: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

const OUTPUT_TILE: u32 = 64u;
const REDUCTION_TILE: u32 = 64u;
const THREADS: u32 = 256u;

var<workgroup> input_tile: array<f32, 4096>;
var<workgroup> weight_tile: array<f32, 4096>;

@compute @workgroup_size(32, 8, 1)
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lane = local_id.y * 32u + local_id.x;
    let input_channels_per_group = params.input_channels / params.groups;
    let output_channels_per_group = params.output_channels / params.groups;
    let inner = input_channels_per_group * params.kernel;

    for (var output_iteration = 0u; output_iteration < 16u; output_iteration++) {
        let output_linear = lane + output_iteration * THREADS;
        let output_time_local = output_linear / OUTPUT_TILE;
        let output_channel_local = output_linear % OUTPUT_TILE;
        let output_time = workgroup_id.x * OUTPUT_TILE + output_time_local;
        let output_channel = workgroup_id.y * OUTPUT_TILE + output_channel_local;
        let valid_output = workgroup_id.z < params.batch
                && output_time < params.output_length
                && output_channel < params.output_channels;
        var sum: f32 = 0.0;
        if (valid_output && params.has_bias != 0u) {
            sum = bias[output_channel];
        }

        for (var k_base = 0u; k_base < inner; k_base = k_base + REDUCTION_TILE) {
            var load = lane;
            loop {
                if (load >= OUTPUT_TILE * REDUCTION_TILE) { break; }
                let time_local = load / REDUCTION_TILE;
                let k_local = load % REDUCTION_TILE;
                let tile_time = workgroup_id.x * OUTPUT_TILE + time_local;
                let k = k_base + k_local;
                var input_value: f32 = 0.0;
                if (workgroup_id.z < params.batch && tile_time < params.output_length && k < inner) {
                    let input_channel = k / params.kernel;
                    let kernel_index = k % params.kernel;
                    let group = (workgroup_id.y * OUTPUT_TILE + output_channel_local)
                            / output_channels_per_group;
                    let source_channel = group * input_channels_per_group + input_channel;
                    let source_time = i32(tile_time * params.stride)
                            - params.padding + i32(kernel_index * params.dilation);
                    if (source_time >= 0 && source_time < i32(params.input_length)) {
                        let input_index = workgroup_id.z * params.input_channels * params.input_length
                                + source_channel * params.input_length + u32(source_time);
                        input_value = input_values[input_index];
                    }
                }
                input_tile[time_local * REDUCTION_TILE + k_local] = input_value;

                let channel_local = load / REDUCTION_TILE;
                let tile_channel = workgroup_id.y * OUTPUT_TILE + channel_local;
                var weight_value: f32 = 0.0;
                if (tile_channel < params.output_channels && k < inner) {
                    weight_value = weights[tile_channel * inner + k];
                }
                weight_tile[channel_local * REDUCTION_TILE + k_local] = weight_value;
                load = load + THREADS;
            }
            workgroupBarrier();
            if (valid_output) {
                for (var k_local = 0u; k_local < REDUCTION_TILE; k_local++) {
                    let k = k_base + k_local;
                    if (k < inner) {
                        sum = sum + input_tile[output_time_local * REDUCTION_TILE + k_local]
                                * weight_tile[output_channel_local * REDUCTION_TILE + k_local];
                    }
                }
            }
            workgroupBarrier();
        }
        if (valid_output) {
            let output_index = workgroup_id.z * params.output_channels * params.output_length
                    + output_channel * params.output_length + output_time;
            output_values[output_index] = sum;
        }
    }
}
