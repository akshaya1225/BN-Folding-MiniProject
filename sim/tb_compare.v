`timescale 1ns/1ps
// Runs BOTH designs side by side, measures latency, checks accuracy vs. the Python golden model.
module tb_compare;
    parameter TOL_FUSED   = 8;    // allowed |error| in Q8.8 LSBs (1 LSB = 1/256)
    parameter TOL_UNFUSED = 16;

    reg clk = 0, rst_n = 0, start = 0;
    always #5 clk = ~clk;                     // 100 MHz

    reg  [8:0] rd_addr = 0;
    wire doneA, doneB;
    wire signed [15:0] rdA, rdB;

    unfused_top dutA (.clk(clk), .rst_n(rst_n), .start(start), .done(doneA), .rd_addr(rd_addr), .rd_data(rdA));
    fused_top   dutB (.clk(clk), .rst_n(rst_n), .start(start), .done(doneB), .rd_addr(rd_addr), .rd_data(rdB));

    reg [15:0] expected [0:511];
    initial $readmemh("expected_output.mem", expected);

    integer cyc, latA, latB, i, dA, dB, maxA, maxB, sumA, sumB, badA, badB, diffAB, maxAB;
    reg gotA, gotB;

    initial begin
        gotA = 0; gotB = 0; cyc = 0; latA = 0; latB = 0;
        maxA = 0; maxB = 0; sumA = 0; sumB = 0; badA = 0; badB = 0; maxAB = 0;
        repeat (4) @(negedge clk);
        rst_n = 1;
        repeat (2) @(negedge clk);
        start = 1; @(negedge clk); start = 0;          // 1-cycle start pulse

        while (!(gotA && gotB) && cyc < 200000) begin
            @(negedge clk); cyc = cyc + 1;
            if (doneB && !gotB) begin gotB = 1; latB = cyc; end
            if (doneA && !gotA) begin gotA = 1; latA = cyc; end
        end

        // read back every output through the read port and compare
        for (i = 0; i < 512; i = i + 1) begin
            @(negedge clk); rd_addr = i;
            @(negedge clk);                             // sync-read data now valid
            dA = rdA - $signed(expected[i]);  if (dA < 0) dA = -dA;
            dB = rdB - $signed(expected[i]);  if (dB < 0) dB = -dB;
            diffAB = rdA - rdB;               if (diffAB < 0) diffAB = -diffAB;
            if (dA > maxA) maxA = dA;   if (dB > maxB) maxB = dB;   if (diffAB > maxAB) maxAB = diffAB;
            sumA = sumA + dA;           sumB = sumB + dB;
            if (dA > TOL_UNFUSED) badA = badA + 1;
            if (dB > TOL_FUSED)   badB = badB + 1;
        end

        $display("=================== RESULTS ===================");
        $display("Design A (UNFUSED): latency = %0d cycles | max err = %0d LSB | mean err = %0d.%02d LSB | out-of-tol = %0d / 512",
                 latA, maxA, sumA/512, (sumA*100/512)%100, badA);
        $display("Design B (FUSED)  : latency = %0d cycles | max err = %0d LSB | mean err = %0d.%02d LSB | out-of-tol = %0d / 512",
                 latB, maxB, sumB/512, (sumB*100/512)%100, badB);
        $display("Max |A - B| = %0d LSB", maxAB);
        $display("Extra cycles caused by unfused BN = %0d (%0d%% more)", latA - latB, (latA-latB)*100/latB);
        if (badA == 0 && badB == 0 && gotA && gotB) $display("TEST PASSED");
        else                                         $display("TEST FAILED");
        $finish;
    end
endmodule
