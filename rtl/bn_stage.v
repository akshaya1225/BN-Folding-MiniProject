// bn_stage.v -- the SEPARATE batch-norm + ReLU stage used only by Design A.
// Reads the conv buffer, computes  gamma * ((x-mu)*inv_std) + beta,  applies ReLU, writes out.
module bn_stage #(
    parameter MU_FILE    = "mu.mem",
    parameter INV_FILE   = "inv_std_dev.mem",
    parameter GAMMA_FILE = "gamma.mem",
    parameter BETA_FILE  = "beta.mem"
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output wire [8:0]         buf_addr,      // read address into conv buffer
    input  wire signed [15:0] buf_data,      // synchronous read data
    output wire               wr_en,
    output wire [8:0]         wr_addr,
    output wire signed [15:0] wr_data,
    output wire               last_wr        // high in the cycle of the final write
);
    reg [15:0] mu_rom [0:7], inv_rom [0:7], gamma_rom [0:7], beta_rom [0:7];
    initial begin
        $readmemh(MU_FILE, mu_rom);       $readmemh(INV_FILE, inv_rom);
        $readmemh(GAMMA_FILE, gamma_rom); $readmemh(BETA_FILE, beta_rom);
    end

    reg        run;
    reg [8:0]  cnt;
    assign buf_addr = cnt;

    reg v1, v2, v3, v4;
    reg [8:0] i1, i2, i3, i4;
    reg signed [31:0] cen, nrm, yv;

    wire signed [15:0] mu_s    = mu_rom   [i1[8:6]];
    wire signed [15:0] inv_s   = inv_rom  [i2[8:6]];
    wire signed [15:0] gamma_s = gamma_rom[i3[8:6]];
    wire signed [15:0] beta_s  = beta_rom [i3[8:6]];

    wire signed [31:0] nrm_n = (cen * inv_s   + 32'sd128) >>> 8;
    wire signed [31:0] y_n   = ((nrm * gamma_s + 32'sd128) >>> 8) + beta_s;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            run<=0; cnt<=0; v1<=0; v2<=0; v3<=0; v4<=0;
            i1<=0; i2<=0; i3<=0; i4<=0; cen<=0; nrm<=0; yv<=0;
        end else begin
            if (start && !run) begin run <= 1; cnt <= 0; end
            else if (run) begin
                cnt <= cnt + 1;
                if (cnt == 9'd511) run <= 0;
            end
            v1 <= run;  i1 <= cnt;                         // buffer data for 'cnt' arrives next cycle
            v2 <= v1;   i2 <= i1;  cen <= buf_data - mu_s;
            v3 <= v2;   i3 <= i2;  nrm <= nrm_n;
            v4 <= v3;   i4 <= i3;  yv  <= y_n;
        end
    end

    assign wr_en   = v4;
    assign wr_addr = i4;
    assign wr_data = (yv <= 0) ? 16'sd0 : (yv > 32'sd32767) ? 16'sh7FFF : yv[15:0];   // ReLU + saturate
    assign last_wr = v4 && (i4 == 9'd511);
endmodule
