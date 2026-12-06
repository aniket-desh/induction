
### Replica main, random filler (primary) (window ≤ 2048)

Candidate copying heads [[3, 1], [3, 6]] (top [3, 6]); previous-token heads [[2, 1]] (top [2, 1]); tracked copying [[3, 0], [3, 1], [3, 6], [4, 6]]; tracked previous-token (K) [[2, 1], [2, 4], [2, 7]], (attention) [[2, 1], [2, 7]]. Status: ok.

| primary pair (A vs B; 'A first' = A crosses earlier; d = t_B − t_A, steps) | onset | half-rise |
|---|---|---|
| attPT L2H1 vs VP_all@3 | A first: d = +369 [+366, +372] | A first: d = +151 [+147, +155] |
| c_src m-c prim @resid_post_2 vs VP_all@3 | A first: d = +337 [+330, +343] | A first: d = +222 [+218, +226] |
| attPT L2H1 vs I | A first: d = +366 [+363, +369] | A first: d = +150 [+147, +154] |
| K@3 vs VP_all@3 (P5 grid) | together within 16 steps: d = +5 [+5, +6] | together within 16 steps: d = +1 [+1, +2] |
| VP_all@3 vs I | together within 16 steps: d = -4 [-4, -3] | together within 16 steps: d = -1 [-3, -0] |
| KZS L2H1 vs VP L3H6 | together within 16 steps: d = -9 [-10, -9] | B first: d = -31 [-35, -28] |

| measurement | plan onset | plan half-rise | crossing onset ± SE | crossing half ± SE | peak | status |
|---|---|---|---|---|---|---|
| I | 624–640 | 720–736 | 634 ± 0 | 721 ± 1 | 1344 | rise |
| D_match | 624–640 | 720–736 | 631 ± 0 | 721 ± 1 | 1344 | rise |
| VP_all@3 | 624–640 | 720–736 | 638 ± 0 | 723 ± 1 | 1344 | rise |
| VP_all@3 (P5 grid) | 624–640 | 704–720 | 636 ± 0 | 716 ± 1 | 1280 | rise |
| K@3 | 624–640 | 704–720 | 631 ± 0 | 715 ± 1 | 1280 | rise |
| c_src m-c prim @resid_post_2 | 288–304 | 496–512 | 301 ± 2 | 501 ± 1 | 624 | rise |
| a_src m-c prim @resid_post_2 | 416–432 | 1120–1136 | 421 ± 42 | 1122 ± 66 | 1744 | rise |
| VP_all@4 | 608–624 | 768–784 | 621 ± 1 | 772 ± 2 | 1168 | rise |
| K@4 | 592–608 | 704–720 | 597 ± 2 | 716 ± 2 | 1280 | rise |
| VP L3H0 | 896–912 | 1280–1536 | 908 ± 3 | 1339 ± 6 | 2048 (edge) | rise |
| attQS L3H0 m-c | 592–608 | 784–800 | 598 ± 1 | 787 ± 2 | 1280 | rise |
| VP L3H1 | 640–656 | 720–736 | 644 ± 0 | 730 ± 1 | 1280 | rise |
| attQS L3H1 m-c | 592–608 | 640–656 | 594 ± 1 | 654 ± 0 | 896 | rise |
| VP L3H6 | 624–640 | 704–720 | 632 ± 0 | 706 ± 1 | 1008 | rise |
| attQS L3H6 m-c | 576–592 | 640–656 | 588 ± 1 | 647 ± 1 | 2048 (edge) | rise |
| VP L4H6 | 608–624 | 736–752 | 614 ± 1 | 750 ± 3 | 1280 | rise |
| attQS L4H6 m-c | 560–576 | 656–672 | 570 ± 2 | 659 ± 1 | 896 | rise |
| KZS L2H1 | 640–656 | 736–752 | 641 ± 0 | 738 ± 2 | 1280 | rise |
| attPT L2H1 | 256–320 | 560–576 | 267 ± 1 | 565 ± 1 | 944 | rise |
| KZS L2H4 | 576–592 | 640–656 | 589 ± 1 | 642 ± 1 | 736 | rise |
| attPT L2H4 | 192–256 | 256–320 | 192 ± 0 | 297 ± 3 | 656 | rise |
| KZS L2H7 | 608–624 | 656–672 | 618 ± 1 | 670 ± 1 | 800 | rise |
| attPT L2H7 | 256–320 | 592–608 | 268 ± 2 | 600 ± 1 | 752 | rise |
| decoder - 0.5 | 592–608 | 640–656 | 604 ± 1 | 649 ± 1 | 1840 | rise |
| decoder m-c | 592–608 | 640–656 | 606 ± 1 | 650 ± 1 | 1840 | rise |
| a_src m-c prim | 912–928 | 1152–1168 | 923 ± 6 | 1154 ± 79 | 1504 | rise |
| dcross m-c prim | 1008–1024 | 1200–1216 | 1019 ± 2 | 1208 ± 4 | 1424 | rise |
| c_src m-c prim | 272–288 | 464–480 | 273 ± 2 | 466 ± 3 | 624 | rise |
| cross m-c prim | 272–288 | 480–496 | 286 ± 2 | 489 ± 2 | 624 | rise |
| a_src m-c band_le8 | 592–608 | 800–816 | 607 ± 4 | 802 ± 9 | 1504 | rise |
| dcross m-c band_le8 | 576–592 | 912–928 | 585 ± 3 | 916 ± 8 | 1488 | rise |
| c_src m-c band_le8 | 288–304 | 480–496 | 290 ± 6 | 484 ± 3 | 624 | rise |
| cross m-c band_le8 | 304–320 | 480–496 | 304 ± 4 | 494 ± 3 | 624 | rise |
| cpool m-c band_le8 | 256–272 | 432–448 | 269 ± 7 | 437 ± 4 | 624 | rise |
| a_src m-c band_16_32 | 800–816 | 1008–1024 | 812 ± 6 | 1018 ± 3 | 1504 | rise |
| dcross m-c band_16_32 | 912–928 | 1120–1136 | 918 ± 30 | 1129 ± 6 | 1424 | rise |
| c_src m-c band_16_32 | 256–272 | 464–480 | 272 ± 4 | 466 ± 37 | 624 | rise |
| cross m-c band_16_32 | 272–288 | 480–496 | 285 ± 3 | 489 ± 5 | 624 | rise |
| cpool m-c band_16_32 | 256–272 | 432–448 | 258 ± 26 | 443 ± 22 | 624 | rise |
| a_src m-c band_ge64 | 608–624 | 640–656 | 621 ± 4 | 648 ± 2 | 720 | rise |
| dcross m-c band_ge64 | 1056–1072 | 1344–1360 | 1061 ± 6 | 1358 ± 21 | 2016 | rise |
| c_src m-c band_ge64 | 272–288 | 464–480 | 277 ± 3 | 470 ± 7 | 624 | rise |
| cross m-c band_ge64 | 288–304 | 480–496 | 298 ± 5 | 493 ± 4 | 624 | rise |
| cpool m-c band_ge64 | 256–272 | 464–480 | 264 ± 31 | 473 ± 8 | 624 | rise |
| relPR m-n ln_final | 656–672 | 720–736 | 669 ± 3 | 723 ± 1 | 832 | rise |
| relPR m-c ln_final | 624–640 | 640–656 | 620 ± 1069 | 656 ± 1203 | 688 | rise |
| relPR m-n resid_post_3 | 624–640 | 752–768 | 632 ± 1 | 758 ± 3 | 1904 | rise |
| relPR m-c resid_post_3 | 1712–1728 | 1888–1904 | 1713 ± 935 | 1893 ± 2 | 2048 (edge) | rise |

Controls: VP_all@3 meas vs P5, max |diff|: 0.0; VP_all@3 meas vs P5, max |diff| / P5 SE: 0.0; VP_all@3 meas vs P5 within 1e-3 (expected on main): True; layers 0-2 all-heads value patch, max m-c in window: {'0': 9.634744515096827e-05, '1': 7.508094139060024e-05, '2': 0.000233157804094238}; layers 0-2 screen exceeds 0.5: False; P5 clean margin vs meas, max |diff|: 0.0; P5 clean margin vs meas within 1e-3: True; I crossing onset: bootstrap SE (meas grid, own baseline rule of dense.order): 0.3947613181647363; I crossing half: bootstrap SE (meas grid, own baseline rule of dense.order): 0.7340825395192966

### Replica main, natural filler (window ≤ 2048)

Candidate copying heads [[3, 1], [3, 5], [3, 6]] (top [3, 6]); previous-token heads [[2, 1]] (top [2, 1]); tracked copying [[3, 0], [3, 1], [3, 6], [4, 6]]; tracked previous-token (K) [[2, 1], [2, 7]], (attention) [[2, 1], [2, 7]]. Status: ok.

| primary pair (A vs B; 'A first' = A crosses earlier; d = t_B − t_A, steps) | onset | half-rise |
|---|---|---|
| attPT L2H1 vs VP_all@3 | A first: d = +356 [+354, +359] | A first: d = +174 [+169, +180] |
| c_src m-c prim @resid_post_2 vs VP_all@3 | A first: d = +326 [+320, +333] | A first: d = +245 [+238, +251] |
| attPT L2H1 vs I | A first: d = +354 [+351, +357] | A first: d = +174 [+169, +179] |
| K@3 vs VP_all@3 (P5 grid) | together within 16 steps: d = +4 [+4, +5] | together within 16 steps: d = +1 [-1, +4] |
| VP_all@3 vs I | together within 16 steps: d = -2 [-3, -2] | together within 16 steps: d = +1 [-1, +3] |
| KZS L2H1 vs VP L3H6 | together within 16 steps: d = -8 [-9, -8] | not resolved: d = -44 [-102, +14] |

| measurement | plan onset | plan half-rise | crossing onset ± SE | crossing half ± SE | peak | status |
|---|---|---|---|---|---|---|
| I | 624–640 | 736–752 | 632 ± 0 | 741 ± 1 | 1344 | rise |
| D_match | 624–640 | 736–752 | 629 ± 0 | 742 ± 1 | 1344 | rise |
| VP_all@3 | 624–640 | 736–752 | 635 ± 0 | 740 ± 1 | 1344 | rise |
| VP_all@3 (P5 grid) | 624–640 | 720–736 | 632 ± 0 | 721 ± 1 | 1008 | rise |
| K@3 | 624–640 | 704–720 | 628 ± 0 | 720 ± 1 | 1280 | rise |
| c_src m-c prim @resid_post_2 | 304–320 | 480–496 | 308 ± 2 | 496 ± 2 | 624 | rise |
| a_src m-c prim @resid_post_2 | 720–736 | 1120–1136 | 726 ± 14 | 1134 ± 25 | 1728 | rise |
| VP_all@4 | 624–640 | 800–816 | 636 ± 1 | 802 ± 4 | 1168 | rise |
| K@4 | 608–624 | 768–784 | 612 ± 1 | 769 ± 3 | 1280 | rise |
| VP L3H0 | 976–992 | 1280–1536 | 988 ± 10 | 1525 ± 8 | 2048 (edge) | rise |
| attQS L3H0 m-c | 592–608 | 784–800 | 598 ± 1 | 786 ± 2 | 1280 | rise |
| VP L3H1 | 640–656 | 720–736 | 641 ± 0 | 730 ± 1 | 2048 (edge) | rise |
| attQS L3H1 m-c | 592–608 | 640–656 | 595 ± 1 | 648 ± 0 | 1008 | rise |
| VP L3H5 | 784–800 | 1024–1280 | 785 ± 2 | 1258 ± 11 | 2048 (edge) | rise |
| attQS L3H5 m-c | 608–624 | 816–832 | 609 ± 1 | 816 ± 5 | 1536 | rise |
| VP L3H6 | 624–640 | 704–720 | 628 ± 0 | 712 ± 1 | 1008 | rise |
| attQS L3H6 m-c | 576–592 | 624–640 | 582 ± 1 | 635 ± 0 | 1008 | rise |
| VP L4H6 | 624–640 | 784–800 | 627 ± 1 | 790 ± 2 | 1280 | rise |
| attQS L4H6 m-c | 576–592 | 656–672 | 580 ± 1 | 669 ± 1 | 912 | rise |
| KZS L2H1 | 624–640 | 752–768 | 637 ± 0 | 756 ± 21 | 1280 | rise |
| attPT L2H1 | 256–320 | 544–560 | 276 ± 1 | 547 ± 1 | 944 | rise |
| KZS L2H7 | 608–624 | 656–672 | 615 ± 1 | 671 ± 1 | 896 | rise |
| attPT L2H7 | 256–320 | 592–608 | 302 ± 2 | 594 ± 1 | 688 | rise |
| decoder - 0.5 | 592–608 | 640–656 | 594 ± 1 | 640 ± 1 | 1936 | rise |
| decoder m-c | 592–608 | 640–656 | 595 ± 1 | 641 ± 1 | 1936 | rise |
| a_src m-c prim | 1008–1024 | 1344–1360 | 1015 ± 1 | 1348 ± 1 | 1504 | rise |
| dcross m-c prim | 928–944 | 1120–1136 | 934 ± 15 | 1131 ± 139 | 1504 | rise |
| c_src m-c prim | 272–288 | 480–496 | 278 ± 2 | 480 ± 5 | 672 | rise |
| cross m-c prim | 288–304 | 480–496 | 294 ± 3 | 484 ± 2 | 624 | rise |
| a_src m-c band_le8 | 688–704 | 864–880 | 689 ± 7 | 874 ± 310 | 1504 | rise |
| dcross m-c band_le8 | 576–592 | 944–960 | 577 ± 3 | 947 ± 3 | 1456 | rise |
| c_src m-c band_le8 | 288–304 | 480–496 | 294 ± 7 | 487 ± 4 | 672 | rise |
| cross m-c band_le8 | 304–320 | 480–496 | 307 ± 4 | 488 ± 3 | 624 | rise |
| cpool m-c band_le8 | 0–256 | 416–432 | 228 ± 25 | 432 ± 5 | 624 | rise |
| a_src m-c band_16_32 | 800–816 | 1088–1104 | 809 ± 5 | 1089 ± 62 | 1504 | rise |
| dcross m-c band_16_32 | 752–768 | 1056–1072 | 756 ± 18 | 1057 ± 9 | 1504 | rise |
| c_src m-c band_16_32 | 272–288 | 480–496 | 277 ± 3 | 486 ± 4 | 672 | rise |
| cross m-c band_16_32 | 288–304 | 480–496 | 295 ± 4 | 486 ± 3 | 624 | rise |
| cpool m-c band_16_32 | 0–256 | 416–432 | 126 ± 14 | 430 ± 11 | 624 | rise |
| a_src m-c band_ge64 | 1120–1136 | 1584–1600 | 1123 ± 4 | 1597 ± 12 | 1872 | rise |
| dcross m-c band_ge64 | 1008–1024 | 1248–1264 | 1018 ± 5 | 1254 ± 77 | 1872 | rise |
| c_src m-c band_ge64 | 272–288 | 480–496 | 286 ± 5 | 481 ± 4 | 672 | rise |
| cross m-c band_ge64 | 288–304 | 480–496 | 302 ± 6 | 487 ± 3 | 624 | rise |
| cpool m-c band_ge64 | 0–256 | 416–432 | 86 ± 10 | 422 ± 15 | 672 | rise |
| relPR m-n ln_final | 608–624 | 704–720 | 615 ± 1 | 705 ± 4 | 1136 | rise |
| relPR m-c ln_final | 1072–1088 | 1072–1088 | – ± – | – ± – | 1088 | no rise detected |
| relPR m-n resid_post_3 | 624–640 | 704–720 | 625 ± 0 | 711 ± 1 | 1008 | rise |
| relPR m-c resid_post_3 | 1712–1728 | 1984–2000 | 1721 ± 4 | 1993 ± 8 | 2048 (edge) | rise |

Controls: VP_all@3 meas vs P5, max |diff|: 0.0; VP_all@3 meas vs P5, max |diff| / P5 SE: 0.0; VP_all@3 meas vs P5 within 1e-3 (expected on main): True; layers 0-2 all-heads value patch, max m-c in window: {'0': 2.45803842820654e-06, '1': 0.0002734254505109372, '2': 0.00026315879055497743}; layers 0-2 screen exceeds 0.5: False; P5 clean margin vs meas, max |diff|: 0.0; P5 clean margin vs meas within 1e-3: True; I crossing onset: bootstrap SE (meas grid, own baseline rule of dense.order): 0.31763409923319225; I crossing half: bootstrap SE (meas grid, own baseline rule of dense.order): 0.9516157094397256

### Replica seed1, random filler (primary) (window ≤ 1536)

Candidate copying heads [[3, 3], [3, 4], [3, 5], [4, 3]] (top [3, 5]); previous-token heads [[2, 6]] (top [2, 6]); tracked copying [[3, 3], [3, 5], [4, 3]]; tracked previous-token (K) [[2, 0], [2, 6]], (attention) [[2, 6]]. Status: ok.

| primary pair (A vs B; 'A first' = A crosses earlier; d = t_B − t_A, steps) | onset | half-rise |
|---|---|---|
| attPT L2H6 vs VP_all@3 | A first: d = +400 [+388, +413] (peak at edge) | A first: d = +158 [+154, +162] (peak at edge) |
| c_src m-c prim @resid_post_2 vs VP_all@3 | not ordered: crossing in the first common gap (raised at grid start) | A first: d = +273 [+266, +280] |
| attPT L2H6 vs I | A first: d = +391 [+379, +404] (peak at edge) | A first: d = +140 [+136, +143] (peak at edge) |
| K@3 vs VP_all@3 (P5 grid) | together within 16 steps: d = +10 [+9, +12] | A first: d = +21 [+18, +24] |
| VP_all@3 vs I | together within 16 steps: d = -10 [-11, -9] | B first: d = -39 [-42, -36] |
| KZS L2H6 vs VP L3H5 | together within 16 steps: d = +1 [+0, +2] | together within 16 steps: d = -4 [-6, -1] |

| measurement | plan onset | plan half-rise | crossing onset ± SE | crossing half ± SE | peak | status |
|---|---|---|---|---|---|---|
| I | 688–704 | 784–800 | 694 ± 0 | 795 ± 1 | 1424 | rise |
| D_match | 688–704 | 784–800 | 690 ± 0 | 794 ± 1 | 1424 | rise |
| VP_all@3 | 688–704 | 832–848 | 704 ± 1 | 834 ± 1 | 1424 | rise |
| VP_all@3 (P5 grid) | 688–704 | 784–800 | 698 ± 1 | 795 ± 2 | 1280 | rise |
| K@3 | 672–688 | 768–784 | 688 ± 1 | 774 ± 2 | 1280 | rise |
| c_src m-c prim @resid_post_2 | 0–384 | 560–576 | 285 ± 7 | 560 ± 2 | 688 | rise |
| a_src m-c prim @resid_post_2 | 1328–1344 | 1392–1408 | – ± – | – ± – | 1440 | no rise detected |
| VP_all@4 | 672–688 | 768–784 | 688 ± 1 | 770 ± 2 | 1424 | rise |
| K@4 | 672–688 | 752–768 | 678 ± 1 | 763 ± 2 | 1008 | rise |
| VP L3H3 | 704–720 | 800–816 | 707 ± 1 | 811 ± 3 | 1280 | rise |
| attQS L3H3 m-c | 656–672 | 736–752 | 667 ± 1 | 738 ± 2 | 1024 | rise |
| VP L3H4 | 736–752 | 960–976 | 740 ± 2 | 972 ± 6 | 1536 (edge) | rise |
| attQS L3H4 m-c | 672–688 | 800–816 | 679 ± 1 | 805 ± 4 | 1536 (edge) | rise |
| VP L3H5 | 688–704 | 768–784 | 695 ± 1 | 782 ± 2 | 1280 | rise |
| attQS L3H5 m-c | 656–672 | 720–736 | 656 ± 1 | 722 ± 2 | 1280 | rise |
| VP L4H3 | 672–688 | 752–768 | 686 ± 1 | 763 ± 2 | 1008 | rise |
| attQS L4H3 m-c | 624–640 | 688–704 | 625 ± 2 | 696 ± 1 | 912 | rise |
| KZS L2H0 | 656–672 | 704–720 | 656 ± 1 | 712 ± 2 | 1008 | rise |
| attPT L2H0 | 192–256 | 384–512 | 217 ± 3 | 495 ± 6 | 720 | rise |
| KZS L2H6 | 688–704 | 784–800 | 694 ± 1 | 785 ± 2 | 1280 | rise |
| attPT L2H6 | 256–320 | 624–640 | 299 ± 4 | 639 ± 1 | 1536 (edge) | rise |
| decoder - 0.5 | 672–688 | 720–736 | 677 ± 1 | 730 ± 2 | 1424 | rise |
| decoder m-c | 672–688 | 720–736 | 677 ± 1 | 730 ± 2 | 1504 | rise |
| a_src m-c prim | 560–576 | 1184–1200 | 574 ± 7 | 1184 ± 588 | 1440 | rise |
| dcross m-c prim | 544–560 | 1248–1264 | 545 ± 3 | 1249 ± 172 | 1440 | rise |
| c_src m-c prim | 0–384 | 512–528 | 191 ± 4 | 513 ± 2 | 672 | rise |
| cross m-c prim | 0–384 | 528–544 | 253 ± 7 | 540 ± 3 | 688 | rise |
| a_src m-c band_le8 | 640–656 | 672–688 | 642 ± 4 | 688 ± 2 | 1456 | rise |
| dcross m-c band_le8 | 608–624 | 672–688 | 619 ± 4 | 676 ± 2 | 1456 | rise |
| c_src m-c band_le8 | 0–384 | 512–528 | 266 ± 21 | 527 ± 3 | 672 | rise |
| cross m-c band_le8 | 0–384 | 544–560 | 345 ± 31 | 558 ± 5 | 672 | rise |
| cpool m-c band_le8 | 0–384 | 512–528 | 177 ± 13 | 512 ± 5 | 672 | rise |
| a_src m-c band_16_32 | 576–592 | 816–832 | 590 ± 8 | 830 ± 26 | 1440 | rise |
| dcross m-c band_16_32 | 576–592 | 912–928 | 577 ± 6 | 918 ± 7 | 1456 | rise |
| c_src m-c band_16_32 | 0–384 | 512–528 | 192 ± 11 | 514 ± 4 | 672 | rise |
| cross m-c band_16_32 | 0–384 | 544–560 | 256 ± 16 | 545 ± 7 | 688 | rise |
| cpool m-c band_16_32 | 0–384 | 496–512 | 159 ± 17 | 511 ± 8 | 672 | rise |
| a_src m-c band_ge64 | 896–912 | 1424–1440 | 901 ± 11 | 1425 ± 1 | 1440 | rise |
| dcross m-c band_ge64 | 544–560 | 1168–1184 | 560 ± 6 | 1175 ± 5 | 1440 | rise |
| c_src m-c band_ge64 | 0–384 | 512–528 | 203 ± 8 | 514 ± 3 | 672 | rise |
| cross m-c band_ge64 | 0–384 | 528–544 | 276 ± 13 | 542 ± 5 | 688 | rise |
| cpool m-c band_ge64 | 0–384 | 512–528 | 188 ± 26 | 517 ± 6 | 688 | rise |
| relPR m-n ln_final | 1008–1024 | 1200–1216 | 1009 ± 1 | 1204 ± 1 | 1280 | rise |
| relPR m-c ln_final | 1280–1296 | 1280–1296 | – ± – | – ± – | 1296 | no rise detected |
| relPR m-n resid_post_3 | 688–704 | 832–848 | 688 ± 1 | 838 ± 4 | 1504 | rise |
| relPR m-c resid_post_3 | 608–624 | 1232–1248 | 608 ± 11 | 1239 ± 2 | 1280 | rise |

Controls: VP_all@3 meas vs P5, max |diff|: 0.11345601667668781; VP_all@3 meas vs P5, max |diff| / P5 SE: 1.6550627685038133; VP_all@3 meas vs P5 within 1e-3 (expected on main): False; layers 0-2 all-heads value patch, max m-c in window: {'0': 1.5535256958780035e-05, '1': 3.0001925021376035e-05, '2': 0.0010640165143437723}; layers 0-2 screen exceeds 0.5: False; P5 clean margin vs meas, max |diff|: 0.0; P5 clean margin vs meas within 1e-3: True; I crossing onset: bootstrap SE (meas grid, own baseline rule of dense.order): 0.4121756106227513; I crossing half: bootstrap SE (meas grid, own baseline rule of dense.order): 0.821441661288072

### Replica seed1, natural filler (window ≤ 1536)

Candidate copying heads [[3, 3], [3, 4], [3, 5], [4, 3]] (top [3, 5]); previous-token heads [[2, 6]] (top [2, 6]); tracked copying [[3, 3], [3, 4], [3, 5], [4, 3]]; tracked previous-token (K) [[2, 0], [2, 6]], (attention) [[2, 6]]. Status: ok.

| primary pair (A vs B; 'A first' = A crosses earlier; d = t_B − t_A, steps) | onset | half-rise |
|---|---|---|
| attPT L2H6 vs VP_all@3 | A first: d = +402 [+395, +409] (peak at edge) | A first: d = +148 [+145, +151] (peak at edge) |
| c_src m-c prim @resid_post_2 vs VP_all@3 | not ordered: crossing in the first common gap (raised at grid start) | A first: d = +288 [+278, +299] |
| attPT L2H6 vs I | A first: d = +394 [+388, +401] (peak at edge) | A first: d = +137 [+134, +140] (peak at edge) |
| K@3 vs VP_all@3 (P5 grid) | together within 16 steps: d = +9 [+8, +10] | not resolved: d = +12 [+8, +16] |
| VP_all@3 vs I | together within 16 steps: d = -8 [-9, -7] | together within 16 steps: d = -5 [-7, -3] |
| KZS L2H6 vs VP L3H5 | together within 16 steps: d = +1 [+0, +2] | together within 16 steps: d = -9 [-12, -6] |

| measurement | plan onset | plan half-rise | crossing onset ± SE | crossing half ± SE | peak | status |
|---|---|---|---|---|---|---|
| I | 688–704 | 832–848 | 694 ± 0 | 832 ± 1 | 1424 | rise |
| D_match | 688–704 | 832–848 | 690 ± 0 | 833 ± 1 | 1424 | rise |
| VP_all@3 | 688–704 | 832–848 | 702 ± 0 | 837 ± 1 | 1424 | rise |
| VP_all@3 (P5 grid) | 688–704 | 784–800 | 697 ± 1 | 787 ± 2 | 1280 | rise |
| K@3 | 672–688 | 768–784 | 688 ± 1 | 775 ± 2 | 1280 | rise |
| c_src m-c prim @resid_post_2 | 0–384 | 544–560 | 227 ± 4 | 549 ± 4 | 688 | rise |
| a_src m-c prim @resid_post_2 | 1328–1344 | 1328–1344 | – ± – | – ± – | 1440 | no rise detected |
| VP_all@4 | 688–704 | 784–800 | 692 ± 0 | 794 ± 1 | 1424 | rise |
| K@4 | 672–688 | 752–768 | 677 ± 1 | 762 ± 2 | 1280 | rise |
| VP L3H3 | 704–720 | 784–800 | 706 ± 1 | 798 ± 2 | 1280 | rise |
| attQS L3H3 m-c | 656–672 | 720–736 | 671 ± 1 | 729 ± 1 | 1024 | rise |
| VP L3H4 | 720–736 | 928–944 | 732 ± 2 | 937 ± 6 | 1536 (edge) | rise |
| attQS L3H4 m-c | 672–688 | 752–768 | 677 ± 1 | 767 ± 1 | 1536 (edge) | rise |
| VP L3H5 | 688–704 | 768–784 | 694 ± 1 | 775 ± 1 | 1280 | rise |
| attQS L3H5 m-c | 656–672 | 704–720 | 658 ± 1 | 714 ± 1 | 1280 | rise |
| VP L4H3 | 672–688 | 752–768 | 684 ± 1 | 760 ± 2 | 1280 | rise |
| attQS L4H3 m-c | 624–640 | 688–704 | 633 ± 1 | 693 ± 1 | 800 | rise |
| KZS L2H0 | 656–672 | 720–736 | 662 ± 2 | 722 ± 3 | 1280 | rise |
| attPT L2H0 | 192–256 | 384–512 | 244 ± 3 | 509 ± 4 | 1280 | rise |
| KZS L2H6 | 688–704 | 784–800 | 693 ± 1 | 784 ± 1 | 1280 | rise |
| attPT L2H6 | 256–320 | 624–640 | 295 ± 2 | 639 ± 1 | 1536 (edge) | rise |
| decoder - 0.5 | 656–672 | 704–720 | 669 ± 1 | 717 ± 1 | 1424 | rise |
| decoder m-c | 656–672 | 704–720 | 670 ± 2 | 717 ± 1 | 1424 | rise |
| a_src m-c prim | 784–800 | 960–976 | 786 ± 572 | 969 ± 2 | 1440 | rise |
| dcross m-c prim | 560–576 | 912–928 | 564 ± 6 | 924 ± 4 | 1440 | rise |
| c_src m-c prim | 0–384 | 496–512 | 158 ± 3 | 502 ± 2 | 688 | rise |
| cross m-c prim | 0–384 | 528–544 | 204 ± 4 | 531 ± 2 | 688 | rise |
| a_src m-c band_le8 | 624–640 | 688–704 | 636 ± 3 | 699 ± 6 | 1456 | rise |
| dcross m-c band_le8 | 608–624 | 656–672 | 614 ± 4 | 672 ± 2 | 1456 | rise |
| c_src m-c band_le8 | 0–384 | 496–512 | 183 ± 7 | 509 ± 5 | 688 | rise |
| cross m-c band_le8 | 0–384 | 528–544 | 230 ± 11 | 531 ± 4 | 688 | rise |
| cpool m-c band_le8 | 0–384 | 464–480 | 122 ± 5 | 466 ± 4 | 656 | rise |
| a_src m-c band_16_32 | 592–608 | 960–976 | 606 ± 12 | 962 ± 4 | 1440 | rise |
| dcross m-c band_16_32 | 576–592 | 896–912 | 579 ± 5 | 897 ± 550 | 1456 | rise |
| c_src m-c band_16_32 | 0–384 | 496–512 | 160 ± 7 | 500 ± 6 | 688 | rise |
| cross m-c band_16_32 | 0–384 | 512–528 | 206 ± 10 | 528 ± 4 | 688 | rise |
| cpool m-c band_16_32 | 0–384 | 464–480 | 114 ± 9 | 469 ± 12 | 688 | rise |
| a_src m-c band_ge64 | 800–816 | 1152–1168 | 804 ± 4 | 1159 ± 6 | 1440 | rise |
| dcross m-c band_ge64 | 560–576 | 1152–1168 | 572 ± 6 | 1161 ± 10 | 1440 | rise |
| c_src m-c band_ge64 | 0–384 | 496–512 | 166 ± 7 | 508 ± 4 | 688 | rise |
| cross m-c band_ge64 | 0–384 | 528–544 | 219 ± 11 | 536 ± 4 | 688 | rise |
| cpool m-c band_ge64 | 0–384 | 480–496 | 109 ± 10 | 482 ± 16 | 688 | rise |
| relPR m-n ln_final | 672–688 | 752–768 | 677 ± 1 | 766 ± 2 | 1280 | rise |
| relPR m-c ln_final | 640–656 | 688–704 | – ± – | – ± – | 752 | no rise detected |
| relPR m-n resid_post_3 | 672–688 | 784–800 | 687 ± 1 | 787 ± 2 | 1424 | rise |
| relPR m-c resid_post_3 | 624–640 | 864–880 | 634 ± 10 | 867 ± 3 | 912 | rise |

Controls: VP_all@3 meas vs P5, max |diff|: 0.04190946040156085; VP_all@3 meas vs P5, max |diff| / P5 SE: 1.0990011965360735; VP_all@3 meas vs P5 within 1e-3 (expected on main): False; layers 0-2 all-heads value patch, max m-c in window: {'0': 5.4806915272820333e-05, '1': 8.00530589610086e-05, '2': 0.0009068115138385716}; layers 0-2 screen exceeds 0.5: False; P5 clean margin vs meas, max |diff|: 0.0; P5 clean margin vs meas within 1e-3: True; I crossing onset: bootstrap SE (meas grid, own baseline rule of dense.order): 0.36873379059404277; I crossing half: bootstrap SE (meas grid, own baseline rule of dense.order): 14.541691420399507

### Replica seed2, random filler (primary) (window ≤ 1536)

Candidate copying heads [[3, 0], [3, 3], [3, 5], [3, 7]] (top [3, 7]); previous-token heads [[2, 2]] (top [2, 2]); tracked copying [[3, 0], [3, 5], [3, 7]]; tracked previous-token (K) [[1, 5], [2, 2], [2, 5], [2, 7]], (attention) [[2, 2], [2, 5]]. Status: ok.

| primary pair (A vs B; 'A first' = A crosses earlier; d = t_B − t_A, steps) | onset | half-rise |
|---|---|---|
| attPT L2H2 vs VP_all@3 | A first: d = +294 [+274, +314] (peak at edge) | A first: d = +98 [+96, +100] (peak at edge) |
| c_src m-c prim @resid_post_2 vs VP_all@3 | not ordered: crossing in the first common gap (raised at grid start) | A first: d = +194 [+189, +200] |
| attPT L2H2 vs I | A first: d = +292 [+272, +312] (peak at edge) | A first: d = +97 [+95, +99] (peak at edge) |
| K@3 vs VP_all@3 (P5 grid) | together within 16 steps: d = +4 [+4, +5] (peak at edge) | together within 16 steps: d = +2 [+1, +3] (peak at edge) |
| VP_all@3 vs I | together within 16 steps: d = -2 [-3, -2] | together within 16 steps: d = -1 [-4, +1] |
| KZS L2H2 vs VP L3H7 | together within 16 steps: d = +11 [+9, +13] (peak at edge) | A first: d = +33 [+28, +37] (peak at edge) |

| measurement | plan onset | plan half-rise | crossing onset ± SE | crossing half ± SE | peak | status |
|---|---|---|---|---|---|---|
| I | 656–672 | 736–752 | 658 ± 0 | 747 ± 1 | 1520 | rise |
| D_match | 640–656 | 736–752 | 656 ± 0 | 747 ± 1 | 1520 | rise |
| VP_all@3 | 656–672 | 736–752 | 660 ± 0 | 748 ± 1 | 1520 | rise |
| VP_all@3 (P5 grid) | 656–672 | 720–736 | 658 ± 0 | 733 ± 1 | 1536 (edge) | rise |
| K@3 | 640–656 | 720–736 | 654 ± 1 | 731 ± 1 | 1536 (edge) | rise |
| c_src m-c prim @resid_post_2 | 0–384 | 544–560 | 254 ± 6 | 554 ± 1 | 656 | rise |
| a_src m-c prim @resid_post_2 | 560–576 | 720–736 | 567 ± 22 | 730 ± 4 | 1504 | rise |
| VP_all@4 | 608–624 | 720–736 | 609 ± 1 | 727 ± 2 | 1040 | rise |
| K@4 | 544–560 | 624–640 | 556 ± 4 | 638 ± 3 | 1536 (edge) | rise |
| VP L3H0 | 640–656 | 704–720 | 653 ± 1 | 719 ± 1 | 960 | rise |
| attQS L3H0 m-c | 608–624 | 656–672 | 612 ± 1 | 666 ± 1 | 896 | rise |
| VP L3H3 | 992–1000 | 1280–1536 | 1000 ± 6 | 1308 ± 4 | 1536 (edge) | rise |
| attQS L3H3 m-c | 608–624 | 800–816 | 611 ± 2 | 807 ± 8 | 1536 (edge) | rise |
| VP L3H5 | 688–704 | 896–912 | 703 ± 1 | 910 ± 3 | 1536 (edge) | rise |
| attQS L3H5 m-c | 624–640 | 688–704 | 635 ± 1 | 704 ± 1 | 1008 | rise |
| VP L3H7 | 672–688 | 800–816 | 676 ± 1 | 801 ± 2 | 1536 (edge) | rise |
| attQS L3H7 m-c | 624–640 | 672–688 | 625 ± 1 | 683 ± 1 | 1000 | rise |
| KZS L1H5 | 624–640 | 672–688 | 628 ± 1 | 672 ± 1 | 816 | rise |
| attPT L1H5 | 256–320 | 576–592 | 305 ± 3 | 582 ± 1 | 736 | rise |
| KZS L2H2 | 656–672 | 768–784 | 665 ± 0 | 768 ± 1 | 1536 (edge) | rise |
| attPT L2H2 | 320–384 | 624–640 | 365 ± 7 | 637 ± 0 | 1536 (edge) | rise |
| KZS L2H5 | 656–672 | 720–736 | 659 ± 1 | 729 ± 2 | 1008 | rise |
| attPT L2H5 | 384–512 | 656–672 | 441 ± 8 | 656 ± 0 | 1008 | rise |
| KZS L2H7 | 608–624 | 656–672 | 619 ± 2 | 665 ± 1 | 736 | rise |
| attPT L2H7 | 192–256 | 384–512 | 196 ± 1 | 390 ± 9 | 704 | rise |
| decoder - 0.5 | 624–640 | 672–688 | 631 ± 1 | 674 ± 1 | 1312 | rise |
| decoder m-c | 624–640 | 672–688 | 632 ± 1 | 674 ± 1 | 1312 | rise |
| a_src m-c prim | 624–640 | 656–672 | 629 ± 3 | 659 ± 3 | 736 | rise |
| dcross m-c prim | 1104–1120 | 1296–1312 | 1107 ± 131 | 1303 ± 1 | 1504 | rise |
| c_src m-c prim | 0–384 | 512–528 | 166 ± 3 | 518 ± 2 | 640 | rise |
| cross m-c prim | 0–384 | 528–544 | 203 ± 4 | 534 ± 3 | 640 | rise |
| a_src m-c band_le8 | 624–640 | 960–976 | 629 ± 6 | 962 ± 3 | 1312 | rise |
| dcross m-c band_le8 | 592–608 | 832–848 | 597 ± 3 | 832 ± 515 | 1520 | rise |
| c_src m-c band_le8 | 0–384 | 512–528 | 225 ± 11 | 528 ± 3 | 640 | rise |
| cross m-c band_le8 | 0–384 | 544–560 | 274 ± 14 | 546 ± 1 | 640 | rise |
| cpool m-c band_le8 | 0–384 | 480–496 | 144 ± 6 | 489 ± 3 | 640 | rise |
| a_src m-c band_16_32 | 1072–1088 | 1184–1200 | 1074 ± 91 | 1195 ± 2 | 1376 | rise |
| dcross m-c band_16_32 | 960–976 | 1184–1200 | 975 ± 9 | 1199 ± 7 | 1536 (edge) | rise |
| c_src m-c band_16_32 | 0–384 | 512–528 | 172 ± 8 | 520 ± 3 | 640 | rise |
| cross m-c band_16_32 | 0–384 | 528–544 | 212 ± 10 | 538 ± 6 | 640 | rise |
| cpool m-c band_16_32 | 0–384 | 512–528 | 153 ± 15 | 519 ± 6 | 656 | rise |
| a_src m-c band_ge64 | 640–656 | 672–688 | 647 ± 4 | 676 ± 10 | 736 | rise |
| dcross m-c band_ge64 | 1184–1200 | 1360–1376 | 1195 ± 4 | 1363 ± 2 | 1536 (edge) | rise |
| c_src m-c band_ge64 | 0–384 | 512–528 | 166 ± 6 | 513 ± 3 | 640 | rise |
| cross m-c band_ge64 | 0–384 | 512–528 | 214 ± 8 | 528 ± 4 | 640 | rise |
| cpool m-c band_ge64 | 0–384 | 512–528 | 162 ± 17 | 514 ± 6 | 640 | rise |
| relPR m-n ln_final | 1184–1200 | 1344–1360 | 1190 ± 1 | 1357 ± 0 | 1376 | rise |
| relPR m-c ln_final | 656–672 | 704–720 | 668 ± 5 | 720 ± 10 | 896 | rise |
| relPR m-n resid_post_3 | 640–656 | 752–768 | 654 ± 1 | 757 ± 2 | 1376 | rise |
| relPR m-c resid_post_3 | 592–608 | 672–688 | 606 ± 7 | 680 ± 3 | 848 | rise |

Controls: VP_all@3 meas vs P5, max |diff|: 0.27908482776820165; VP_all@3 meas vs P5, max |diff| / P5 SE: 2.606782042739945; VP_all@3 meas vs P5 within 1e-3 (expected on main): False; layers 0-2 all-heads value patch, max m-c in window: {'0': 6.458913730966742e-06, '1': 3.284106287537725e-05, '2': 0.0034275436822402603}; layers 0-2 screen exceeds 0.5: False; P5 clean margin vs meas, max |diff|: 0.0; P5 clean margin vs meas within 1e-3: True; I crossing onset: bootstrap SE (meas grid, own baseline rule of dense.order): 0.29925070355767297; I crossing half: bootstrap SE (meas grid, own baseline rule of dense.order): 1.6396117640495043

### Replica seed2, natural filler (window ≤ 1536)

Candidate copying heads [[3, 0], [3, 5], [3, 6], [3, 7]] (top [3, 7]); previous-token heads [[2, 2]] (top [2, 2]); tracked copying [[3, 0], [3, 5], [3, 7]]; tracked previous-token (K) [[1, 5], [2, 2], [2, 5], [2, 7]], (attention) [[2, 2], [2, 5]]. Status: ok.

| primary pair (A vs B; 'A first' = A crosses earlier; d = t_B − t_A, steps) | onset | half-rise |
|---|---|---|
| attPT L2H2 vs VP_all@3 | A first: d = +312 [+297, +327] (peak at edge) | A first: d = +101 [+99, +103] (peak at edge) |
| c_src m-c prim @resid_post_2 vs VP_all@3 | not ordered: crossing in the first common gap (raised at grid start) | A first: d = +205 [+199, +210] |
| attPT L2H2 vs I | A first: d = +308 [+293, +323] (peak at edge) | A first: d = +100 [+98, +101] (peak at edge) |
| K@3 vs VP_all@3 (P5 grid) | together within 16 steps: d = +6 [+5, +6] | together within 16 steps: d = +3 [+2, +4] |
| VP_all@3 vs I | together within 16 steps: d = -3 [-3, -2] | together within 16 steps: d = -3 [-5, -1] |
| KZS L2H2 vs VP L3H7 | together within 16 steps: d = +14 [+12, +15] (peak at edge) | together within 16 steps: d = +6 [+1, +12] (peak at edge) |

| measurement | plan onset | plan half-rise | crossing onset ± SE | crossing half ± SE | peak | status |
|---|---|---|---|---|---|---|
| I | 640–656 | 752–768 | 656 ± 0 | 759 ± 1 | 1344 | rise |
| D_match | 640–656 | 752–768 | 651 ± 0 | 759 ± 1 | 1344 | rise |
| VP_all@3 | 656–672 | 752–768 | 659 ± 0 | 762 ± 1 | 1344 | rise |
| VP_all@3 (P5 grid) | 656–672 | 720–736 | 656 ± 0 | 735 ± 1 | 1280 | rise |
| K@3 | 640–656 | 720–736 | 651 ± 1 | 732 ± 1 | 1280 | rise |
| c_src m-c prim @resid_post_2 | 0–384 | 544–560 | 245 ± 6 | 557 ± 2 | 656 | rise |
| a_src m-c prim @resid_post_2 | 544–560 | 640–656 | 549 ± 24 | 647 ± 13 | 1504 | rise |
| VP_all@4 | 608–624 | 752–768 | 621 ± 2 | 761 ± 1 | 1136 | rise |
| K@4 | 576–592 | 656–672 | 577 ± 2 | 667 ± 5 | 1536 (edge) | rise |
| VP L3H0 | 640–656 | 704–720 | 647 ± 0 | 711 ± 2 | 880 | rise |
| attQS L3H0 m-c | 592–608 | 656–672 | 604 ± 1 | 656 ± 1 | 736 | rise |
| VP L3H5 | 704–720 | 944–960 | 707 ± 1 | 953 ± 2 | 1536 (edge) | rise |
| attQS L3H5 m-c | 624–640 | 688–704 | 637 ± 1 | 703 ± 1 | 880 | rise |
| VP L3H6 | 720–736 | 1024–1280 | 729 ± 3 | 1081 ± 7 | 1536 (edge) | rise |
| attQS L3H6 m-c | 640–656 | 752–768 | 640 ± 1 | 762 ± 6 | 1280 | rise |
| VP L3H7 | 672–688 | 800–816 | 675 ± 1 | 809 ± 2 | 1536 (edge) | rise |
| attQS L3H7 m-c | 624–640 | 672–688 | 628 ± 1 | 678 ± 1 | 880 | rise |
| KZS L1H5 | 624–640 | 656–672 | 626 ± 1 | 670 ± 1 | 816 | rise |
| attPT L1H5 | 256–320 | 560–576 | 299 ± 2 | 571 ± 2 | 736 | rise |
| KZS L2H2 | 656–672 | 800–816 | 662 ± 0 | 803 ± 2 | 1536 (edge) | rise |
| attPT L2H2 | 320–384 | 624–640 | 345 ± 5 | 634 ± 0 | 1536 (edge) | rise |
| KZS L2H5 | 656–672 | 720–736 | 657 ± 1 | 732 ± 1 | 1008 | rise |
| attPT L2H5 | 384–512 | 640–656 | 434 ± 6 | 645 ± 1 | 1008 | rise |
| KZS L2H7 | 608–624 | 656–672 | 618 ± 1 | 663 ± 1 | 736 | rise |
| attPT L2H7 | 192–256 | 384–512 | 218 ± 2 | 440 ± 6 | 736 | rise |
| decoder - 0.5 | 624–640 | 656–672 | 624 ± 1 | 664 ± 1 | 1344 | rise |
| decoder m-c | 624–640 | 656–672 | 625 ± 1 | 665 ± 1 | 1344 | rise |
| a_src m-c prim | 624–640 | 656–672 | 631 ± 2 | 660 ± 1 | 736 | rise |
| dcross m-c prim | 960–976 | 1200–1216 | 964 ± 5 | 1201 ± 4 | 1536 (edge) | rise |
| c_src m-c prim | 0–384 | 512–528 | 177 ± 5 | 527 ± 2 | 704 | rise |
| cross m-c prim | 0–384 | 528–544 | 193 ± 5 | 529 ± 4 | 656 | rise |
| a_src m-c band_le8 | 784–800 | 1184–1200 | 789 ± 4 | 1185 ± 2 | 1376 | rise |
| dcross m-c band_le8 | 592–608 | 656–672 | 594 ± 2 | 665 ± 5 | 1520 | rise |
| c_src m-c band_le8 | 0–384 | 544–560 | 197 ± 9 | 546 ± 3 | 704 | rise |
| cross m-c band_le8 | 0–384 | 528–544 | 206 ± 9 | 537 ± 7 | 656 | rise |
| cpool m-c band_le8 | 0–384 | 480–496 | 127 ± 5 | 490 ± 5 | 656 | rise |
| a_src m-c band_16_32 | 640–656 | 656–672 | 641 ± 3 | 666 ± 2 | 704 | rise |
| dcross m-c band_16_32 | 512–528 | 1120–1136 | 523 ± 8 | 1130 ± 43 | 1536 (edge) | rise |
| c_src m-c band_16_32 | 0–384 | 512–528 | 182 ± 7 | 527 ± 3 | 704 | rise |
| cross m-c band_16_32 | 0–384 | 512–528 | 189 ± 7 | 523 ± 2 | 656 | rise |
| cpool m-c band_16_32 | 0–384 | 480–496 | 111 ± 8 | 484 ± 6 | 656 | rise |
| a_src m-c band_ge64 | 624–640 | 656–672 | 633 ± 4 | 663 ± 2 | 736 | rise |
| dcross m-c band_ge64 | 960–976 | 1296–1312 | 973 ± 45 | 1298 ± 1 | 1536 (edge) | rise |
| c_src m-c band_ge64 | 0–384 | 512–528 | 170 ± 7 | 524 ± 3 | 656 | rise |
| cross m-c band_ge64 | 0–384 | 528–544 | 204 ± 8 | 535 ± 5 | 656 | rise |
| cpool m-c band_ge64 | 0–384 | 496–512 | 112 ± 9 | 504 ± 28 | 656 | rise |
| relPR m-n ln_final | 640–656 | 736–752 | 645 ± 1 | 743 ± 2 | 1312 | rise |
| relPR m-c ln_final | 832–848 | 832–848 | 788 ± 61 | 839 ± 2 | 848 | rise |
| relPR m-n resid_post_3 | 640–656 | 720–736 | 650 ± 1 | 720 ± 1 | 1312 | rise |
| relPR m-c resid_post_3 | 624–640 | 688–704 | 637 ± 3 | 696 ± 5 | 848 | rise |

Controls: VP_all@3 meas vs P5, max |diff|: 0.08153999106677112; VP_all@3 meas vs P5, max |diff| / P5 SE: 0.8448122087635646; VP_all@3 meas vs P5 within 1e-3 (expected on main): False; layers 0-2 all-heads value patch, max m-c in window: {'0': 4.479684457692201e-05, '1': 0.0001879649234979297, '2': 0.005573706993952025}; layers 0-2 screen exceeds 0.5: False; P5 clean margin vs meas, max |diff|: 0.0; P5 clean margin vs meas within 1e-3: True; I crossing onset: bootstrap SE (meas grid, own baseline rule of dense.order): 0.3511787796023925; I crossing half: bootstrap SE (meas grid, own baseline rule of dense.order): 0.8459976966165591

### Replica perm, random filler (primary) (window ≤ 1536)

Candidate copying heads [[3, 1], [3, 6], [4, 6]] (top [3, 6]); previous-token heads [[2, 1]] (top [2, 1]); tracked copying [[3, 1], [3, 6], [4, 6], [4, 7]]; tracked previous-token (K) [[2, 1], [2, 4], [2, 7]], (attention) [[2, 1], [2, 7]]. Status: ok.

| primary pair (A vs B; 'A first' = A crosses earlier; d = t_B − t_A, steps) | onset | half-rise |
|---|---|---|
| attPT L2H1 vs VP_all@3 | A first: d = +356 [+349, +362] | A first: d = +152 [+148, +155] |
| c_src m-c prim @resid_post_2 vs VP_all@3 | not ordered: crossing in the first common gap (raised at grid start) | A first: d = +224 [+215, +232] |
| attPT L2H1 vs I | A first: d = +352 [+346, +359] | A first: d = +151 [+147, +154] |
| K@3 vs VP_all@3 (P5 grid) | together within 16 steps: d = +7 [+6, +8] | together within 16 steps: d = +4 [+2, +5] |
| VP_all@3 vs I | together within 16 steps: d = -4 [-4, -3] | together within 16 steps: d = -1 [-3, +0] |
| KZS L2H1 vs VP L3H6 | together within 16 steps: d = -8 [-10, -7] | B first: d = -35 [-40, -30] |

| measurement | plan onset | plan half-rise | crossing onset ± SE | crossing half ± SE | peak | status |
|---|---|---|---|---|---|---|
| I | 640–656 | 720–736 | 642 ± 0 | 728 ± 1 | 1200 | rise |
| D_match | 624–640 | 720–736 | 638 ± 0 | 727 ± 1 | 1200 | rise |
| VP_all@3 | 640–656 | 720–736 | 645 ± 0 | 729 ± 1 | 1200 | rise |
| VP_all@3 (P5 grid) | 640–656 | 720–736 | 644 ± 0 | 724 ± 2 | 1280 | rise |
| K@3 | 624–640 | 720–736 | 637 ± 1 | 721 ± 2 | 1280 | rise |
| c_src m-c prim @resid_post_2 | 0–384 | 496–512 | 161 ± 4 | 505 ± 3 | 640 | rise |
| a_src m-c prim @resid_post_2 | 0–384 | 976–992 | 336 ± 114 | 977 ± 173 | 1504 | rise |
| VP_all@4 | 624–640 | 752–768 | 634 ± 1 | 764 ± 2 | 1088 | rise |
| K@4 | 608–624 | 704–720 | 613 ± 2 | 712 ± 3 | 1280 | rise |
| VP L3H1 | 640–656 | 736–752 | 654 ± 1 | 750 ± 2 | 1280 | rise |
| attQS L3H1 m-c | 592–608 | 656–672 | 602 ± 1 | 662 ± 1 | 912 | rise |
| VP L3H6 | 640–656 | 704–720 | 640 ± 0 | 712 ± 1 | 960 | rise |
| attQS L3H6 m-c | 592–608 | 640–656 | 593 ± 1 | 653 ± 1 | 800 | rise |
| VP L4H6 | 608–624 | 720–736 | 622 ± 2 | 726 ± 3 | 1280 | rise |
| attQS L4H6 m-c | 576–592 | 656–672 | 578 ± 3 | 666 ± 2 | 960 | rise |
| VP L4H7 | 640–656 | 768–784 | 652 ± 1 | 772 ± 2 | 1280 | rise |
| attQS L4H7 m-c | 592–608 | 656–672 | 596 ± 1 | 670 ± 1 | 880 | rise |
| KZS L2H1 | 640–656 | 736–752 | 648 ± 1 | 747 ± 2 | 1280 | rise |
| attPT L2H1 | 256–320 | 560–576 | 289 ± 2 | 574 ± 1 | 1280 | rise |
| KZS L2H4 | 592–608 | 640–656 | 593 ± 2 | 648 ± 2 | 768 | rise |
| attPT L2H4 | 192–256 | 320–384 | 194 ± 1 | 323 ± 7 | 672 | rise |
| KZS L2H7 | 624–640 | 672–688 | 627 ± 0 | 682 ± 1 | 832 | rise |
| attPT L2H7 | 384–512 | 608–624 | 390 ± 6 | 615 ± 1 | 736 | rise |
| decoder - 0.5 | 608–624 | 656–672 | 612 ± 1 | 660 ± 1 | 1472 | rise |
| decoder m-c | 608–624 | 656–672 | 613 ± 1 | 660 ± 1 | 1472 | rise |
| a_src m-c prim | 912–928 | 1152–1168 | 923 ± 51 | 1160 ± 4 | 1456 | rise |
| dcross m-c prim | 1008–1024 | 1232–1248 | 1014 ± 2 | 1237 ± 75 | 1456 | rise |
| c_src m-c prim | 0–384 | 448–464 | 116 ± 2 | 457 ± 2 | 624 | rise |
| cross m-c prim | 0–384 | 464–480 | 138 ± 3 | 475 ± 3 | 624 | rise |
| a_src m-c band_le8 | 608–624 | 768–784 | 610 ± 3 | 773 ± 34 | 1456 | rise |
| dcross m-c band_le8 | 592–608 | 880–896 | 592 ± 4 | 895 ± 99 | 1456 | rise |
| c_src m-c band_le8 | 0–384 | 464–480 | 134 ± 6 | 470 ± 4 | 624 | rise |
| cross m-c band_le8 | 0–384 | 496–512 | 153 ± 6 | 497 ± 6 | 624 | rise |
| cpool m-c band_le8 | 0–384 | 432–448 | 100 ± 4 | 438 ± 6 | 624 | rise |
| a_src m-c band_16_32 | 768–784 | 1008–1024 | 778 ± 54 | 1009 ± 4 | 1456 | rise |
| dcross m-c band_16_32 | 880–896 | 1072–1088 | 890 ± 7 | 1080 ± 4 | 1456 | rise |
| c_src m-c band_16_32 | 0–384 | 448–464 | 111 ± 6 | 458 ± 6 | 640 | rise |
| cross m-c band_16_32 | 0–384 | 480–496 | 134 ± 8 | 483 ± 30 | 640 | rise |
| cpool m-c band_16_32 | 0–384 | 448–464 | 109 ± 8 | 460 ± 7 | 640 | rise |
| a_src m-c band_ge64 | 624–640 | 656–672 | 635 ± 3 | 660 ± 5 | 800 | rise |
| dcross m-c band_ge64 | 1056–1072 | 1280–1296 | 1053 ± 16 | 1281 ± 8 | 1504 | rise |
| c_src m-c band_ge64 | 0–384 | 448–464 | 121 ± 5 | 461 ± 4 | 624 | rise |
| cross m-c band_ge64 | 0–384 | 496–512 | 148 ± 6 | 496 ± 9 | 624 | rise |
| cpool m-c band_ge64 | 0–384 | 464–480 | 129 ± 12 | 471 ± 10 | 640 | rise |
| relPR m-n ln_final | 1088–1104 | 1088–1104 | 1092 ± 0 | 1097 ± 0 | 1104 | rise |
| relPR m-c ln_final | 624–640 | 656–672 | 620 ± 13 | 658 ± 15 | 752 | rise |
| relPR m-n resid_post_3 | 624–640 | 736–752 | 638 ± 1 | 752 ± 3 | 1424 | rise |
| relPR m-c resid_post_3 | 1088–1104 | 1088–1104 | 1094 ± 1 | 1098 ± 1 | 1104 | rise |

Controls: VP_all@3 meas vs P5, max |diff|: 0.16441673186197292; VP_all@3 meas vs P5, max |diff| / P5 SE: 1.5317198951267588; VP_all@3 meas vs P5 within 1e-3 (expected on main): False; layers 0-2 all-heads value patch, max m-c in window: {'0': 0.00010118362676318308, '1': 4.710387141434088e-05, '2': 0.00077908664206916}; layers 0-2 screen exceeds 0.5: False; P5 clean margin vs meas, max |diff|: 0.0; P5 clean margin vs meas within 1e-3: True; I crossing onset: bootstrap SE (meas grid, own baseline rule of dense.order): 0.3395967499236895; I crossing half: bootstrap SE (meas grid, own baseline rule of dense.order): 0.7693242674722224

### Replica perm, natural filler (window ≤ 1536)

Candidate copying heads [[3, 1], [3, 6], [4, 6]] (top [3, 6]); previous-token heads [[2, 1]] (top [2, 1]); tracked copying [[3, 1], [3, 6], [4, 6], [4, 7]]; tracked previous-token (K) [[2, 1], [2, 4], [2, 7]], (attention) [[2, 1], [2, 7]]. Status: ok.

| primary pair (A vs B; 'A first' = A crosses earlier; d = t_B − t_A, steps) | onset | half-rise |
|---|---|---|
| attPT L2H1 vs VP_all@3 | A first: d = +348 [+343, +353] | A first: d = +165 [+159, +171] |
| c_src m-c prim @resid_post_2 vs VP_all@3 | not ordered: crossing in the first common gap (raised at grid start) | A first: d = +223 [+215, +231] |
| attPT L2H1 vs I | A first: d = +345 [+340, +350] | A first: d = +171 [+166, +177] |
| K@3 vs VP_all@3 (P5 grid) | together within 16 steps: d = +5 [+4, +6] | together within 16 steps: d = -6 [-9, -2] |
| VP_all@3 vs I | together within 16 steps: d = -3 [-3, -2] | together within 16 steps: d = +1 [-1, +4] |
| KZS L2H1 vs VP L3H6 | together within 16 steps: d = -12 [-12, -11] (peak at edge) | B first: d = -67 [-72, -62] (peak at edge) |

| measurement | plan onset | plan half-rise | crossing onset ± SE | crossing half ± SE | peak | status |
|---|---|---|---|---|---|---|
| I | 624–640 | 736–752 | 639 ± 0 | 739 ± 1 | 1376 | rise |
| D_match | 624–640 | 736–752 | 635 ± 0 | 740 ± 1 | 1376 | rise |
| VP_all@3 | 640–656 | 736–752 | 642 ± 0 | 738 ± 1 | 1264 | rise |
| VP_all@3 (P5 grid) | 640–656 | 720–736 | 641 ± 0 | 727 ± 3 | 1280 | rise |
| K@3 | 624–640 | 720–736 | 636 ± 1 | 733 ± 3 | 1280 | rise |
| c_src m-c prim @resid_post_2 | 0–384 | 512–528 | 164 ± 4 | 515 ± 3 | 640 | rise |
| a_src m-c prim @resid_post_2 | 784–800 | 1104–1120 | 741 ± 29 | 1104 ± 297 | 1408 | rise |
| VP_all@4 | 640–656 | 784–800 | 643 ± 1 | 791 ± 2 | 1280 | rise |
| K@4 | 624–640 | 752–768 | 627 ± 1 | 755 ± 4 | 1536 (edge) | rise |
| VP L3H1 | 640–656 | 736–752 | 651 ± 1 | 746 ± 2 | 1280 | rise |
| attQS L3H1 m-c | 592–608 | 640–656 | 604 ± 1 | 654 ± 1 | 1280 | rise |
| VP L3H6 | 624–640 | 704–720 | 634 ± 0 | 708 ± 2 | 960 | rise |
| attQS L3H6 m-c | 576–592 | 640–656 | 586 ± 1 | 641 ± 1 | 1280 | rise |
| VP L4H6 | 624–640 | 768–784 | 633 ± 1 | 771 ± 5 | 1536 (edge) | rise |
| attQS L4H6 m-c | 576–592 | 656–672 | 588 ± 2 | 668 ± 1 | 880 | rise |
| VP L4H7 | 656–672 | 800–816 | 668 ± 1 | 814 ± 3 | 1280 | rise |
| attQS L4H7 m-c | 608–624 | 672–688 | 610 ± 1 | 681 ± 1 | 880 | rise |
| KZS L2H1 | 640–656 | 768–784 | 646 ± 1 | 776 ± 2 | 1536 (edge) | rise |
| attPT L2H1 | 256–320 | 560–576 | 293 ± 2 | 564 ± 1 | 1280 | rise |
| KZS L2H4 | 592–608 | 640–656 | 592 ± 1 | 647 ± 1 | 768 | rise |
| attPT L2H4 | 192–256 | 320–384 | 215 ± 1 | 360 ± 3 | 672 | rise |
| KZS L2H7 | 624–640 | 672–688 | 625 ± 1 | 679 ± 1 | 1000 | rise |
| attPT L2H7 | 320–384 | 592–608 | 366 ± 5 | 607 ± 1 | 736 | rise |
| decoder - 0.5 | 592–608 | 640–656 | 600 ± 1 | 650 ± 1 | 1264 | rise |
| decoder m-c | 592–608 | 640–656 | 601 ± 1 | 650 ± 1 | 1280 | rise |
| a_src m-c prim | 960–976 | 1248–1264 | 960 ± 93 | 1264 ± 18 | 1520 | rise |
| dcross m-c prim | 880–896 | 1072–1088 | 887 ± 2 | 1086 ± 4 | 1456 | rise |
| c_src m-c prim | 0–384 | 464–480 | 122 ± 3 | 464 ± 3 | 656 | rise |
| cross m-c prim | 0–384 | 464–480 | 142 ± 3 | 477 ± 3 | 640 | rise |
| a_src m-c band_le8 | 608–624 | 880–896 | 613 ± 4 | 890 ± 2 | 1520 | rise |
| dcross m-c band_le8 | 576–592 | 848–864 | 581 ± 3 | 850 ± 5 | 1520 | rise |
| c_src m-c band_le8 | 0–384 | 464–480 | 130 ± 5 | 471 ± 5 | 656 | rise |
| cross m-c band_le8 | 0–384 | 496–512 | 146 ± 6 | 496 ± 39 | 640 | rise |
| cpool m-c band_le8 | 0–384 | 432–448 | 98 ± 4 | 438 ± 6 | 640 | rise |
| a_src m-c band_16_32 | 800–816 | 960–976 | 802 ± 224 | 972 ± 2 | 1504 | rise |
| dcross m-c band_16_32 | 736–752 | 1040–1056 | 738 ± 566 | 1043 ± 4 | 1456 | rise |
| c_src m-c band_16_32 | 0–384 | 464–480 | 124 ± 4 | 466 ± 5 | 656 | rise |
| cross m-c band_16_32 | 0–384 | 464–480 | 140 ± 5 | 476 ± 5 | 640 | rise |
| cpool m-c band_16_32 | 0–384 | 432–448 | 95 ± 5 | 438 ± 13 | 640 | rise |
| a_src m-c band_ge64 | 624–640 | 640–656 | 626 ± 3 | 644 ± 3 | 704 | rise |
| dcross m-c band_ge64 | 960–976 | 1248–1264 | 968 ± 5 | 1257 ± 51 | 1456 | rise |
| c_src m-c band_ge64 | 0–384 | 464–480 | 131 ± 5 | 474 ± 5 | 656 | rise |
| cross m-c band_ge64 | 0–384 | 496–512 | 149 ± 6 | 500 ± 5 | 640 | rise |
| cpool m-c band_ge64 | 0–384 | 432–448 | 94 ± 7 | 446 ± 15 | 656 | rise |
| relPR m-n ln_final | 624–640 | 704–720 | 625 ± 1 | 707 ± 4 | 912 | rise |
| relPR m-c ln_final | 864–880 | 864–880 | – ± – | – ± – | 1040 | no rise detected |
| relPR m-n resid_post_3 | 624–640 | 704–720 | 631 ± 1 | 716 ± 1 | 1200 | rise |
| relPR m-c resid_post_3 | 1104–1120 | 1184–1200 | 1112 ± 1198 | 1185 ± 1744 | 1200 | rise |

Controls: VP_all@3 meas vs P5, max |diff|: 0.05291574039499025; VP_all@3 meas vs P5, max |diff| / P5 SE: 1.6962006637965423; VP_all@3 meas vs P5 within 1e-3 (expected on main): False; layers 0-2 all-heads value patch, max m-c in window: {'0': 1.6780766297112375e-05, '1': 0.00026071109535526676, '2': 0.0002109771638743041}; layers 0-2 screen exceeds 0.5: False; P5 clean margin vs meas, max |diff|: 0.0; P5 clean margin vs meas within 1e-3: True; I crossing onset: bootstrap SE (meas grid, own baseline rule of dense.order): 0.39300566317878655; I crossing half: bootstrap SE (meas grid, own baseline rule of dense.order): 1.0440997502529492

### Same order in all four replicas? (main at the common window W = 1536)

| cell / pair / level | main | others resolved same way | same order all runs | together all runs | not resolved anywhere | per-run orders |
|---|---|---|---|---|---|---|
| random pair1 onset | A first | 3 | False | False | False | main: A first (+369); seed1: A first (+400); seed2: A first (+294); perm: A first (+356) |
| random pair1 half | A first | 3 | False | False | False | main: A first (+151); seed1: A first (+158); seed2: A first (+98); perm: A first (+152) |
| random pair2 onset | A first | 0 | False | False | False | main: A first (+337); seed1: not ordered: crossing in the first common gap (raised at grid start); seed2: not ordered: crossing in the first common gap (raised at grid start); perm: not ordered: crossing in the first common gap (raised at grid start) |
| random pair2 half | A first | 3 | False | False | False | main: A first (+222); seed1: A first (+273); seed2: A first (+194); perm: A first (+224) |
| random pair3 onset | A first | 3 | False | False | False | main: A first (+366); seed1: A first (+391); seed2: A first (+292); perm: A first (+352) |
| random pair3 half | A first | 3 | False | False | False | main: A first (+150); seed1: A first (+140); seed2: A first (+97); perm: A first (+151) |
| random pair4 onset | together | 0 | False | True | False | main: together within 16 steps (+5); seed1: together within 16 steps (+10); seed2: together within 16 steps (+4); perm: together within 16 steps (+7) |
| random pair4 half | together | 0 | False | False | False | main: together within 16 steps (+1); seed1: A first (+21); seed2: together within 16 steps (+2); perm: together within 16 steps (+4) |
| random pair5 onset | together | 0 | False | True | False | main: together within 16 steps (-4); seed1: together within 16 steps (-10); seed2: together within 16 steps (-2); perm: together within 16 steps (-4) |
| random pair5 half | together | 0 | False | False | False | main: together within 16 steps (-1); seed1: B first (-39); seed2: together within 16 steps (-1); perm: together within 16 steps (-1) |
| random pair6 onset | together | 0 | False | True | False | main: together within 16 steps (-9); seed1: together within 16 steps (+1); seed2: together within 16 steps (+11); perm: together within 16 steps (-8) |
| random pair6 half | B first | 1 | False | False | False | main: B first (-31); seed1: together within 16 steps (-4); seed2: A first (+33); perm: B first (-35) |
| natural pair1 onset | A first | 3 | False | False | False | main: A first (+356); seed1: A first (+402); seed2: A first (+312); perm: A first (+348) |
| natural pair1 half | A first | 3 | False | False | False | main: A first (+174); seed1: A first (+148); seed2: A first (+101); perm: A first (+165) |
| natural pair2 onset | A first | 0 | False | False | False | main: A first (+326); seed1: not ordered: crossing in the first common gap (raised at grid start); seed2: not ordered: crossing in the first common gap (raised at grid start); perm: not ordered: crossing in the first common gap (raised at grid start) |
| natural pair2 half | A first | 3 | False | False | False | main: A first (+245); seed1: A first (+288); seed2: A first (+205); perm: A first (+223) |
| natural pair3 onset | A first | 3 | False | False | False | main: A first (+354); seed1: A first (+394); seed2: A first (+308); perm: A first (+345) |
| natural pair3 half | A first | 3 | False | False | False | main: A first (+174); seed1: A first (+137); seed2: A first (+100); perm: A first (+171) |
| natural pair4 onset | together | 0 | False | True | False | main: together within 16 steps (+4); seed1: together within 16 steps (+9); seed2: together within 16 steps (+6); perm: together within 16 steps (+5) |
| natural pair4 half | together | 0 | False | False | False | main: together within 16 steps (+1); seed1: not resolved (+12); seed2: together within 16 steps (+3); perm: together within 16 steps (-6) |
| natural pair5 onset | together | 0 | False | True | False | main: together within 16 steps (-2); seed1: together within 16 steps (-8); seed2: together within 16 steps (-3); perm: together within 16 steps (-3) |
| natural pair5 half | together | 0 | False | True | False | main: together within 16 steps (+1); seed1: together within 16 steps (-5); seed2: together within 16 steps (-3); perm: together within 16 steps (+1) |
| natural pair6 onset | together | 0 | False | True | False | main: together within 16 steps (-8); seed1: together within 16 steps (+1); seed2: together within 16 steps (+14); perm: together within 16 steps (-12) |
| natural pair6 half | not resolved | 0 | False | False | False | main: not resolved (-44); seed1: together within 16 steps (-9); seed2: together within 16 steps (+6); perm: B first (-67) |
