// conv_engine.v  -- shared 3x3 convolution engine (1 MAC, pipelined)
// Used by BOTH designs so the comparison is fair.
// Layout: input  addr = ci*64 + ih*8 + iw
//         weight addr = co*36 + ci*9 + kh*3 + kw
//         output idx  = co*64 + h*8 + w
// Format: Q8.8 in/out, Q16.16 accumulator, zero padding = 1
module conv_engine #(
    parameter IN_FILE = "input_X.mem",
    parameter W_FILE  = "weights_W.mem",
    parameter B_FILE  = "bias_b.mem"
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                out_valid,   // 1 when out_data is a finished conv result
    output reg  [8:0]         out_idx,
    output reg  signed [15:0] out_data,    // Q8.8, saturated, NO relu
    output reg                done         // 1-cycle pulse together with the last result
);
    // ---------------- memories (synchronous read -> BRAM) ----------------
    (* ram_style = "block" *) reg [15:0] in_mem [0:255];
    (* ram_style = "block" *) reg [15:0] w_mem  [0:287];
    reg [15:0] b_rom [0:7];
    initial begin
        $readmemh(IN_FILE, in_mem);
        $readmemh(W_FILE,  w_mem);
        $readmemh(B_FILE,  b_rom);
    end

    // ---------------- stage 0: counters / address generation ----------------
    reg        running;
    reg [2:0]  co, h, w;
    reg [1:0]  ci;
    reg [1:0]  kh, kw;

    wire signed [4:0] ih = $signed({2'b00, h}) + $signed({3'b000, kh}) - 5'sd1;
    wire signed [4:0] iw = $signed({2'b00, w}) + $signed({3'b000, kw}) - 5'sd1;
    wire inpad = (ih < 0) || (ih > 7) || (iw < 0) || (iw > 7);

    wire [7:0] in_addr = inpad ? 8'd0 : ({ci, 6'b0} + {ih[2:0], 3'b0} + {5'b0, iw[2:0]});
    wire [8:0] w_addr  = co*9'd36 + ci*9'd9 + kh*9'd3 + kw;

    wire first_tap = (ci == 0) && (kh == 0) && (kw == 0);
    wire last_tap  = (ci == 3) && (kh == 2) && (kw == 2);
    wire last_out  = (co == 7) && (h == 7) && (w == 7);

    // ---------------- stage 1: memory data arrives ----------------
    reg        s1_valid, s1_first, s1_last, s1_pad;
    reg [8:0]  s1_idx;
    reg [2:0]  s1_co;
    reg signed [15:0] x_q, w_q;

    // ---------------- stage 2: multiply ----------------
    reg        s2_valid, s2_first, s2_last;
    reg [8:0]  s2_idx;
    reg [2:0]  s2_co;
    reg signed [31:0] s2_prod;

    // ---------------- stage 3: accumulate ----------------
    reg signed [31:0] acc;
    wire signed [15:0] bias_s = b_rom[s2_co];
    wire signed [31:0] bias_ext = {{8{bias_s[15]}}, bias_s, 8'b0};   // Q8.8 -> Q16.16
    wire signed [31:0] acc_n = (s2_first ? bias_ext : acc) + s2_prod;
    wire signed [31:0] rnd   = (acc_n + 32'sd128) >>> 8;             // back to Q8.8 with rounding
    wire signed [15:0] sat   = (rnd >  32'sd32767)  ? 16'sh7FFF :
                               (rnd < -32'sd32768)  ? 16'sh8000 : rnd[15:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            running <= 0; co<=0; h<=0; w<=0; ci<=0; kh<=0; kw<=0;
            s1_valid<=0; s2_valid<=0; out_valid<=0; done<=0; acc<=0;
            s1_first<=0; s1_last<=0; s1_pad<=0; s1_idx<=0; s1_co<=0;
            s2_first<=0; s2_last<=0; s2_idx<=0; s2_co<=0; s2_prod<=0;
            out_idx<=0; out_data<=0; x_q<=0; w_q<=0;
        end else begin
            // ---- stage 0 ----
            if (start && !running) begin
                running <= 1; co<=0; h<=0; w<=0; ci<=0; kh<=0; kw<=0;
            end else if (running) begin
                if (kw != 2) kw <= kw + 1;
                else begin
                    kw <= 0;
                    if (kh != 2) kh <= kh + 1;
                    else begin
                        kh <= 0;
                        if (ci != 3) ci <= ci + 1;
                        else begin
                            ci <= 0;
                            if (w != 7) w <= w + 1;
                            else begin
                                w <= 0;
                                if (h != 7) h <= h + 1;
                                else begin
                                    h <= 0;
                                    if (co != 7) co <= co + 1;
                                    else running <= 0;
                                end
                            end
                        end
                    end
                end
            end

            // ---- stage 1 (registers capture address-stage info; BRAMs output data) ----
            s1_valid <= running;
            s1_first <= first_tap;
            s1_last  <= last_tap;
            s1_pad   <= inpad;
            s1_idx   <= {co, h, w};
            s1_co    <= co;
            x_q      <= in_mem[in_addr];
            w_q      <= w_mem[w_addr];

            // ---- stage 2 ----
            s2_valid <= s1_valid;
            s2_first <= s1_first;
            s2_last  <= s1_last;
            s2_idx   <= s1_idx;
            s2_co    <= s1_co;
            s2_prod  <= s1_pad ? 32'sd0 : (x_q * w_q);

            // ---- stage 3 ----
            out_valid <= 0;
            done      <= 0;
            if (s2_valid) begin
                acc <= acc_n;
                if (s2_last) begin
                    out_valid <= 1;
                    out_idx   <= s2_idx;
                    out_data  <= sat;
                    if (s2_idx == 9'd511) done <= 1;
                end
            end
        end
    end
endmodule
