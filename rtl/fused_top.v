// fused_top.v -- DESIGN B: BN folded into the weights offline.
// Hardware = conv engine + ReLU + output memory. NO batch-norm hardware.
module fused_top #(
    parameter IN_FILE = "input_X.mem",
    parameter W_FILE  = "weights_W_prime.mem",   // folded weights W'
    parameter B_FILE  = "bias_b_prime.mem"       // folded bias    b'
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    input  wire [8:0]         rd_addr,
    output reg  signed [15:0] rd_data
);
    wire               c_valid, c_done;
    wire [8:0]         c_idx;
    wire signed [15:0] c_data;

    conv_engine #(.IN_FILE(IN_FILE), .W_FILE(W_FILE), .B_FILE(B_FILE)) u_conv (
        .clk(clk), .rst_n(rst_n), .start(start),
        .out_valid(c_valid), .out_idx(c_idx), .out_data(c_data), .done(c_done)
    );

    (* ram_style = "block" *) reg signed [15:0] out_mem [0:511];

    always @(posedge clk) begin
        if (c_valid) out_mem[c_idx] <= (c_data[15]) ? 16'sd0 : c_data;   // ReLU
        rd_data <= out_mem[rd_addr];
    end

    always @(posedge clk or negedge rst_n)
        if (!rst_n) done <= 0; else done <= c_done;   // 1 cycle later: last write has landed
endmodule
