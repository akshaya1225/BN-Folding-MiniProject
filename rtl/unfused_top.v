// unfused_top.v -- DESIGN A: conv -> intermediate BUFFER (extra BRAM) -> separate BN stage -> output.
module unfused_top #(
    parameter IN_FILE = "input_X.mem",
    parameter W_FILE  = "weights_W.mem",     // ORIGINAL weights
    parameter B_FILE  = "bias_b.mem"         // ORIGINAL bias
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

    // ---- the extra intermediate buffer that unfused BN requires ----
    (* ram_style = "block" *) reg signed [15:0] conv_buf [0:511];
    wire [8:0]         bn_rd_addr;
    reg  signed [15:0] bn_rd_data;
    always @(posedge clk) begin
        if (c_valid) conv_buf[c_idx] <= c_data;
        bn_rd_data <= conv_buf[bn_rd_addr];
    end

    // start BN pass one cycle after the last conv result is stored
    reg bn_start;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) bn_start <= 0; else bn_start <= c_done;

    wire               bn_we, bn_last;
    wire [8:0]         bn_wa;
    wire signed [15:0] bn_wd;

    bn_stage u_bn (
        .clk(clk), .rst_n(rst_n), .start(bn_start),
        .buf_addr(bn_rd_addr), .buf_data(bn_rd_data),
        .wr_en(bn_we), .wr_addr(bn_wa), .wr_data(bn_wd), .last_wr(bn_last)
    );

    (* ram_style = "block" *) reg signed [15:0] out_mem [0:511];
    always @(posedge clk) begin
        if (bn_we) out_mem[bn_wa] <= bn_wd;
        rd_data <= out_mem[rd_addr];
    end

    always @(posedge clk or negedge rst_n)
        if (!rst_n) done <= 0; else done <= bn_last;
endmodule
