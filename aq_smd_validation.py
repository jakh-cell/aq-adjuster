#!/usr/bin/env python3
"""
AQ Adjuster v1.0 - exploratory retrospective validation on the real public
Server Machine Dataset (SMD) released with OmniAnomaly (Su et al., KDD 2019).

Copyright (c) 2026 Jackson Korakianitis - MIT License

Data source: https://github.com/NetManAIOps/OmniAnomaly, folder
ServerMachineDataset, commit 7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4.
The pinned commit archive is downloaded, hash-checked and cached locally under
~/.cache/aq-adjuster/smd/. It is NOT committed to this repository. For offline
use and CI, a compact derived table (examples/smd_derived.json) holds the
per-machine envelopes and per-window statistics computed from the raw data.

    python3 aq_smd_validation.py --out examples/real_world_smd_validation.json
    python3 aq_smd_validation.py --data-dir /path/to/archive.zip          # offline
    python3 aq_smd_validation.py --data-dir /path/to/OmniAnomaly          # offline
    python3 aq_smd_validation.py --derived examples/smd_derived.json
    python3 aq_smd_validation.py --write-derived examples/smd_derived.json

DISCLAIMER: exploratory retrospective mapping of public data, not a safety or
certification result.

Standard library only. Python 3.9+.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import aq_formula  # noqa: E402
import aq_head_to_head as h2h  # noqa: E402
import aq_calibration_lodo as lodo  # noqa: E402

__version__ = "1.0.0"
COPYRIGHT = "Copyright (c) 2026 Jackson Korakianitis - MIT License"

DATASET_NAME = "Server Machine Dataset (SMD), OmniAnomaly"
REPO_URL = "https://github.com/NetManAIOps/OmniAnomaly"
REPO_COMMIT = "7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4"
ARCHIVE_URL = REPO_URL + "/archive/" + REPO_COMMIT + ".zip"
ARCHIVE_NAME = "omnianomaly-7fb0e0a.zip"
ARCHIVE_BYTES = 105339616
ARCHIVE_SHA256 = "5bcce77823a9ed2ea872c733895ccb6a7edb40476306ab8626b49481803b831e"
DATASET_LICENSE = ("MIT License (ServerMachineDataset/LICENSE, Copyright (c) 2021 NetManAIOps-SMD; "
                   "repository LICENSE, Copyright (c) 2021 NetManAIOps-OmniAnomaly)")
DATASET_CITATION = (
    "Su, Y., Zhao, Y., Niu, C., Liu, R., Sun, W., & Pei, D. (2019). Robust Anomaly Detection for "
    "Multivariate Time Series through Stochastic Recurrent Neural Network. Proceedings of the 25th "
    "ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD 2019). "
    "Data: https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset"
)
METRIC_NAMES_SOURCE = (
    "Column names are not in the dataset files. They were given by the OmniAnomaly repository "
    "maintainer in https://github.com/NetManAIOps/OmniAnomaly/issues/22 (comment of 2021-02-02)."
)
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "aq-adjuster", "smd")
DERIVED_PATH = os.path.join(ROOT, "examples", "smd_derived.json")
DEFAULT_OUT = os.path.join(ROOT, "examples", "real_world_smd_validation.json")

DISCLAIMER = "Exploratory retrospective mapping of public data, not a safety or certification result."

N_METRICS = 38
SCALE_FLOOR = 0.05
NOT_OBSERVABLE_DEFAULT = 50.0
POINT_LIKE_MAX_LEN = 10

METRIC_NAMES = (
    "cpu_r", "load_1", "load_5", "load_15", "mem_shmem", "mem_u", "mem_u_e", "total_mem",
    "disk_q", "disk_r", "disk_rb", "disk_svc", "disk_u", "disk_w", "disk_wa", "disk_wb",
    "si", "so", "eth1_fi", "eth1_fo", "eth1_pi", "eth1_po", "tcp_tw", "tcp_use",
    "active_opens", "curr_estab", "in_errs", "in_segs", "listen_overflows", "out_rsts",
    "out_segs", "passive_opens", "retransegs", "tcp_timeouts", "udp_in_dg", "udp_out_dg",
    "udp_rcv_buf_errs", "udp_snd_buf_errs",
)
# 0-based column indices per subsystem group.
GROUPS = {
    "cpu": (0, 1, 2, 3),
    "memory": (4, 5, 6, 7, 16, 17),  # si/so are swap-in/swap-out, treated as memory
    "disk": (8, 9, 10, 11, 12, 13, 14, 15),
    "network": tuple(range(18, 38)),
}

# sha256 and byte size of every file under ServerMachineDataset at REPO_COMMIT.
FILE_MANIFEST = {
    "ServerMachineDataset/LICENSE": (1072, "c9bef1aab5be4ae6e0735a9f5974de043b8a1894bd8a2a7a163e36027b8895df"),
    "ServerMachineDataset/interpretation_label/machine-1-1.txt": (311, "ea2b75dacb9cd140d81962203b18706e8e85d70c87dcced69746a37ba133fa48"),
    "ServerMachineDataset/interpretation_label/machine-1-2.txt": (294, "761b4b339a14d4781f34a3cd03fb3d983b01e3bece3f638fa21bb887128d3a11"),
    "ServerMachineDataset/interpretation_label/machine-1-3.txt": (352, "dbe9970c43e64445b89211f26eb13f0eccb4da869deaea298218d7c094672c8f"),
    "ServerMachineDataset/interpretation_label/machine-1-4.txt": (421, "25978fb0b28261b327a6a50e21ec0c7a232b6a2ad796b1a023b7bfc3d3c19c8a"),
    "ServerMachineDataset/interpretation_label/machine-1-5.txt": (276, "c3ab9437aeb07763bba39298dc99905a9365f27f441411d979a9bb66e26a53e9"),
    "ServerMachineDataset/interpretation_label/machine-1-6.txt": (1127, "2cc68339b99fbf9ec0891c2a081c2d05ee04087a766d6200572fc74e99867f8f"),
    "ServerMachineDataset/interpretation_label/machine-1-7.txt": (499, "3a272c538dce66358e9d8f7c18f62f14c652ffb1e52dfc18464cd092860a363b"),
    "ServerMachineDataset/interpretation_label/machine-1-8.txt": (494, "0908b5d09296f8379a70c055fdf7e5ebd5f19419e886eab7fca0c766512187ae"),
    "ServerMachineDataset/interpretation_label/machine-2-1.txt": (389, "fe4e3a67039d46045b9a3b18fd4dd6138f5c228447fcefb0c5f4beb1f46ede37"),
    "ServerMachineDataset/interpretation_label/machine-2-2.txt": (313, "a27f31facae7a9948ab6ba4ce039271df95763c53c1de7f7db699c317db7b233"),
    "ServerMachineDataset/interpretation_label/machine-2-3.txt": (329, "2ae064468235de25955439978c56d8fb217bf4682eab73636834e9d69086a777"),
    "ServerMachineDataset/interpretation_label/machine-2-4.txt": (460, "b559b694af8d02d23714ea74c526e85f951e1b57b0cb9d59dcd677da84947327"),
    "ServerMachineDataset/interpretation_label/machine-2-5.txt": (513, "7a83c2c8058f60c76c9b57cdeafb857594fc92c09f77fe704d2910f554b1cd87"),
    "ServerMachineDataset/interpretation_label/machine-2-6.txt": (320, "31f40cffdcc5ff99f00eb605fcfc30fe1fe80b4a59aef6567110cbd3d27e9074"),
    "ServerMachineDataset/interpretation_label/machine-2-7.txt": (457, "61b6ffc489cc22c3c08c514c59dde1bc6a0f3991cc964aff0626555e151241fe"),
    "ServerMachineDataset/interpretation_label/machine-2-8.txt": (106, "9d8a9f766645f5cca4c9dd48cbeea15db5defe872c0e6eb002e575a9c381c844"),
    "ServerMachineDataset/interpretation_label/machine-2-9.txt": (376, "253ca7dab14449f92c7ee08a270b0627808c5dc715ff39ded1cc492ef62fce52"),
    "ServerMachineDataset/interpretation_label/machine-3-1.txt": (151, "52f67a2be8538138b614850392a232b3f96c9eda987eba41aa2c31b534fd3e2f"),
    "ServerMachineDataset/interpretation_label/machine-3-10.txt": (416, "cd1f1df76a273f3df12bc5389850a0376a361256e0a9ebd6014e08e216661eb7"),
    "ServerMachineDataset/interpretation_label/machine-3-11.txt": (159, "ebfd4cd3802c4813de72003d5cee76905c9912d5c0f81403708881e187d27083"),
    "ServerMachineDataset/interpretation_label/machine-3-2.txt": (188, "3b76375af29ae9bd873f0746650d293cdb043235953c7b3ca19d893971a44c69"),
    "ServerMachineDataset/interpretation_label/machine-3-3.txt": (785, "25da8eda22a12fedc4a3009351d6bbbfa45ed5d5f7b7aaec458840bae2378239"),
    "ServerMachineDataset/interpretation_label/machine-3-4.txt": (166, "0a43f6c9ca99345a95ad7de615f275c72692c905e9e92061cdf28ce488a390fc"),
    "ServerMachineDataset/interpretation_label/machine-3-5.txt": (254, "baf251f03b57247b4f15f77e48f5238beb16a429c6211d599a825c69c23f6d96"),
    "ServerMachineDataset/interpretation_label/machine-3-6.txt": (379, "add62013ecd204670dedf2f0b4c4960ccbcbecf77088dd7712e4714c6311d7f6"),
    "ServerMachineDataset/interpretation_label/machine-3-7.txt": (247, "55534eeb66ba496b494c8bac83fe6102d45308bfd2411d152a633d003a20b0c2"),
    "ServerMachineDataset/interpretation_label/machine-3-8.txt": (226, "7dda43ca582298295fc84348fd577f7f8b0c6ab67be94bf1e8f9adcf1f26992b"),
    "ServerMachineDataset/interpretation_label/machine-3-9.txt": (166, "8f1e4987c967faefb63ad7ebd9d6f01101507e3d908336e4e86bde33b1cb8acb"),
    "ServerMachineDataset/test/machine-1-1.txt": (9739818, "bdb801d8d52ce6b0c4a20c310edf31b5cee9bc82eb84fb38e7d4a19309b16ddb"),
    "ServerMachineDataset/test/machine-1-2.txt": (8103348, "f409991af7c049d3f286a8cf89dc2fa99114bea8753f6c3aea4bd24cb03eb015"),
    "ServerMachineDataset/test/machine-1-3.txt": (8106426, "f3c134d45ffa7aed66587dba893111396c8c7ea3b6fa7f76895955b26b1a75ef"),
    "ServerMachineDataset/test/machine-1-4.txt": (8107794, "98ade00e57eac63e8f81a506a8e848803b58590835ab2b3cf53d1f0459900bd3"),
    "ServerMachineDataset/test/machine-1-5.txt": (8107452, "98b8979f21b4b68c7308f38dd093b9bff4275814578365103c692f28f60f61c5"),
    "ServerMachineDataset/test/machine-1-6.txt": (8101638, "0797fe4bfd25ef13c830955cb9f2a36b4c9d5da265b8e91702408b6b048267f4"),
    "ServerMachineDataset/test/machine-1-7.txt": (8104374, "785a3f542ef6ac171a3af55c534f9ca598d53fa0371010172c72e33af4588d16"),
    "ServerMachineDataset/test/machine-1-8.txt": (8105058, "b8784c3b4169f8a0a2ed9f47b00070d72ed214dae0307553b8cfdb80c712d779"),
    "ServerMachineDataset/test/machine-2-1.txt": (8103348, "2d103661799271be958227907950a1c76803356442d60a4070671cc0abbefb20"),
    "ServerMachineDataset/test/machine-2-2.txt": (8105400, "1cb0dd0a4b8738b184c62bb07700e6800e029f7a76a715fe0ee147c603b2f2c8"),
    "ServerMachineDataset/test/machine-2-3.txt": (8101638, "eaa24c78ff438eec2f847c09eb4de6ab8dbe8a0bb8d77b52ac4ecdee5bd21a7d"),
    "ServerMachineDataset/test/machine-2-4.txt": (8101638, "85ba3101b9ab6a7684cd897b2d4c78e85caa6f5ef1c4f0e153479f4fca01cf38"),
    "ServerMachineDataset/test/machine-2-5.txt": (8101638, "842588acfb9299735a785757fcadd98cc7f69b6a511d28e54e1af05c5e95137b"),
    "ServerMachineDataset/test/machine-2-6.txt": (9830106, "c895144b7c7fb1ff960f506132d5aeefebce4325efad908d071fb7df5b3b1cf1"),
    "ServerMachineDataset/test/machine-2-7.txt": (8104032, "58c3dfd109437ccbedab9d36608d32874c2ae5473484c5941f85349baf32cef8"),
    "ServerMachineDataset/test/machine-2-8.txt": (8106426, "846207955c546f0c3ea57aa7032b8e3c207ad67632a0605c8273f182059d1a72"),
    "ServerMachineDataset/test/machine-2-9.txt": (9822924, "8d93ccd1a6606de3f665cb2e905d206b60ad2b2a58f47e9561b9bb67a2cd4f28"),
    "ServerMachineDataset/test/machine-3-1.txt": (9815400, "b110b204ba4919250351eba7aa253d73ab54af0cf18e272b9b284de5fa7df88d"),
    "ServerMachineDataset/test/machine-3-10.txt": (8103006, "febaf197d4a8864f3a70a5e5c0926d6dab8f1b515cf0d90d31ee81a22d80392f"),
    "ServerMachineDataset/test/machine-3-11.txt": (9814032, "c62f52e65d1b892ef8c556b38aa5c1d3504cf0cdd97a94e7df08985b922d7af0"),
    "ServerMachineDataset/test/machine-3-2.txt": (8106426, "5f83ded5fbfb9b682030bdd7dd82eb53a77f9caa3773ddcc7e38db73c25db46e"),
    "ServerMachineDataset/test/machine-3-3.txt": (8106426, "ecc3140ce24869a44ebac9b03ca372fb1a6eb7e5bde96946f1a350283d4b152a"),
    "ServerMachineDataset/test/machine-3-4.txt": (8100954, "07e1b43e20b7d8300fcd4b4f45ea47ea8c851f3dbd7d1fe971139c32f039357e"),
    "ServerMachineDataset/test/machine-3-5.txt": (8102322, "85dbb13b3076981ad917f42081b71a1440d8b2aafd9bee626f0d1cacff43fcd6"),
    "ServerMachineDataset/test/machine-3-6.txt": (9824292, "04f746a4dde41adbfe5727c6ff77839d1b0b21d6d65bdb0253557e0391c5d44c"),
    "ServerMachineDataset/test/machine-3-7.txt": (9817110, "a4588c1f39905d03bd24fce65052e7b175fba336d081843325ef780c9ed8cdad"),
    "ServerMachineDataset/test/machine-3-8.txt": (9816768, "fa79d5dad3a703fbc13faf0eab26d9466b74789f2bb0d22776f2adaa4236f085"),
    "ServerMachineDataset/test/machine-3-9.txt": (9819846, "5a8968c269a8a3562e54235aa05344b262f44829c2bae04cf9f5d364f388310d"),
    "ServerMachineDataset/test_label/machine-1-1.txt": (56958, "cddf33441ae480c6074e173c897d4715eb893f24a7078d3d3e1b79b200c7cd19"),
    "ServerMachineDataset/test_label/machine-1-2.txt": (47388, "c2dbb3e4f89c9eb48f30fd1ddae48b80e7ae7ad7ca9abf2ffd71b6557ef2bb20"),
    "ServerMachineDataset/test_label/machine-1-3.txt": (47406, "755d57179625682172ae85f9483749cff576ff3282d0af294271a40ab6ea7b28"),
    "ServerMachineDataset/test_label/machine-1-4.txt": (47414, "a470a3f7b66ec3d080fc5ee3d9565e0f3bfcfa16a1650259f771736327fa9a8b"),
    "ServerMachineDataset/test_label/machine-1-5.txt": (47412, "e7e2e611e12b5e9e2558ed955ad271f1f408fbdd7fbbfdfc72eb745ade567815"),
    "ServerMachineDataset/test_label/machine-1-6.txt": (47378, "8359ffa67b5421b0b9967ccf396a58c7b3bf52fa24c3f95e6b9df6486f1d6365"),
    "ServerMachineDataset/test_label/machine-1-7.txt": (47394, "24b3ce00bf2c56b571775a2b28d4e50ed27d050d77a031fa16c11ef3e51809b8"),
    "ServerMachineDataset/test_label/machine-1-8.txt": (47398, "8019476032c4c5b4b80127cfb9e74ee7d57fbbd558aa15097518713e16463a47"),
    "ServerMachineDataset/test_label/machine-2-1.txt": (47388, "416dd20a447f38b8d9394382293ed44f509c1c3f99c4aa2fbff179498626dbdc"),
    "ServerMachineDataset/test_label/machine-2-2.txt": (47400, "b09e71b3aafe71d9ee73a4058b30efcf67dc80df98d3b7b7a8ec019ea3b769c4"),
    "ServerMachineDataset/test_label/machine-2-3.txt": (47378, "5768ce5280cb5ce4bee6d8bb3c7105819574d5e82f7d517d61495efa9d4f566e"),
    "ServerMachineDataset/test_label/machine-2-4.txt": (47378, "c26a6dabfd2ab4aec34c40919100e13e52e17ad0e6b702dd038f582b2c633b01"),
    "ServerMachineDataset/test_label/machine-2-5.txt": (47378, "9966e4092bece4e0ef60ef54d85396c49c22da64334aad82a9fc2f3842d2ef15"),
    "ServerMachineDataset/test_label/machine-2-6.txt": (57486, "6fe3dd209542dc6a20879618c40ef6f5d55ce60f2da2902c311d9f0fff3c1ee0"),
    "ServerMachineDataset/test_label/machine-2-7.txt": (47392, "d9d7aceca750277dd28883f7b5b34da3653652ea9c96de78baa84daeebc4a9b7"),
    "ServerMachineDataset/test_label/machine-2-8.txt": (47406, "22fbe94e06e56b6035fcc10383bac90d84ff4604f9063009a3940747f92d8105"),
    "ServerMachineDataset/test_label/machine-2-9.txt": (57444, "eab9425847aa5c7c63485047a49b1bfc9cf44ed88a0d1be84e2fd0a16d0ba895"),
    "ServerMachineDataset/test_label/machine-3-1.txt": (57400, "549348a9c63ed922e85157885bcb21289a8c9f5af94b50147a21cb7b928220ec"),
    "ServerMachineDataset/test_label/machine-3-10.txt": (47386, "d2b87c9c1d1950f0b29eaca0edf4706b917984799f6d9b5c1472435832fe3abd"),
    "ServerMachineDataset/test_label/machine-3-11.txt": (57392, "ce306777bd66e9ea81de726018e440d49afcc98415cb0db7d99367dddf398f1b"),
    "ServerMachineDataset/test_label/machine-3-2.txt": (47406, "1bbf4223cc6083f718f1d6022e2a48d48af44b08cdfa80048aa51af34d5111c3"),
    "ServerMachineDataset/test_label/machine-3-3.txt": (47406, "4e2c657f613759f11f167c5540d047723d41d8a3c76467fa4daafcc8a7112035"),
    "ServerMachineDataset/test_label/machine-3-4.txt": (47374, "5c1f09b85c53d1936eff1e044c5f7413b07f10fd641934b4aba9b2669485b7be"),
    "ServerMachineDataset/test_label/machine-3-5.txt": (47382, "8a17a0dff8cc0062124997d665a2055cc1c08daffffb9a63ccfd21f7d10bea8f"),
    "ServerMachineDataset/test_label/machine-3-6.txt": (57452, "2bef9db1d998172c61008f593a7537377179ef4f24963001203c1e48345e9b61"),
    "ServerMachineDataset/test_label/machine-3-7.txt": (57410, "80b3a19dfd0af2d800c2388474543bdcb723ba582b0f4a986d68f920b757c73c"),
    "ServerMachineDataset/test_label/machine-3-8.txt": (57408, "dc834a5b5e9a194f5367423c29410afcb622e0e47d7d3362979dd280de713220"),
    "ServerMachineDataset/test_label/machine-3-9.txt": (57426, "bdaf308affb4653e3e5826177e7e27c883294d2fa8cf48364850ef5a4dac2282"),
    "ServerMachineDataset/train/machine-1-1.txt": (9739818, "ecebd2933ccdc1126e2abbfb538762dbde16410cebc77257a7b96e1e1fbcf753"),
    "ServerMachineDataset/train/machine-1-2.txt": (8103348, "7f6f63ec34ce616c87b4c30d66fd52ad1b21149634ae3ff7bb1827a76d6ef79a"),
    "ServerMachineDataset/train/machine-1-3.txt": (8106084, "a4ef16a49d921e0ba9497ce2690d3833eb4a85f9a8a88392de4c3fde42e413ac"),
    "ServerMachineDataset/train/machine-1-4.txt": (8107452, "2ec56c43f91684aa4751a6b72d359669266712dd69bdc7efda3dc60c0ade1156"),
    "ServerMachineDataset/train/machine-1-5.txt": (8107110, "69061055f43413863434cb9c0424c14b13a7a0817056a8fd9439e53dc365fc0b"),
    "ServerMachineDataset/train/machine-1-6.txt": (8101296, "27e1765c04c2a5d08f39d98e7979e7764886fc733c36382fe081157a5ac0b9d8"),
    "ServerMachineDataset/train/machine-1-7.txt": (8104374, "dddb9f770bdb8b1b952263e0cc4f000b6f8ec612941dd3eb7a303994f257edf8"),
    "ServerMachineDataset/train/machine-1-8.txt": (8104716, "3b46e9754ec06bebd0bf3fe68dbe28b2a4b67298e795c9501d97f42083e337fc"),
    "ServerMachineDataset/train/machine-2-1.txt": (8103006, "d6eb13ff74a537cf33686319fffdd4cdcb394862570a3acd519b4c37af97cd2e"),
    "ServerMachineDataset/train/machine-2-2.txt": (8105058, "e2e0f52994c8c884f9552c6289e42268d9d988ba7c7abadcc0d8dcd8ba993c30"),
    "ServerMachineDataset/train/machine-2-3.txt": (8101296, "d2b0fc37d08cb727438598a1b09ced94f71f7792a9b4d057242e2ce8f2580e13"),
    "ServerMachineDataset/train/machine-2-4.txt": (8101638, "077a5c18649b9d260d8dcbd4cfbf10b16cb83719a52013410cf3b5dc6a802fa6"),
    "ServerMachineDataset/train/machine-2-5.txt": (8101296, "940cdf20a8345fdeeb8043efd7ce9f7506fe0e7f5f89f8b50edf19b61b304136"),
    "ServerMachineDataset/train/machine-2-6.txt": (9830106, "dc30adaef939060aebea3836c691e3d1bb47da593fa43553acbc52c6825dc8ae"),
    "ServerMachineDataset/train/machine-2-7.txt": (8104032, "32e9d88b18bf1b377a2bd0a6d5de2a766f36c58781e76dbe2491b0347557dec2"),
    "ServerMachineDataset/train/machine-2-8.txt": (8106084, "01ae9289566e3518cf738518a25edb0812f889e8ed1dada057f4693ac5dda23c"),
    "ServerMachineDataset/train/machine-2-9.txt": (9822924, "465db893338b6f14985dd30ac2ff20a319246bb8584cd0a9a4aaacf52cbc2f1f"),
    "ServerMachineDataset/train/machine-3-1.txt": (9815400, "c1186ac085809c0590467dd42f4f12180012ebd994c1e615250dbed2a3588111"),
    "ServerMachineDataset/train/machine-3-10.txt": (8102664, "8f8258b3a85fe8aa5badb05e66b0cdd3405be5f180f0d418bc24c30503207fd2"),
    "ServerMachineDataset/train/machine-3-11.txt": (9813690, "a2e531cf2bf9b8d833a0b6e7c42a596b1d3a64578a1c140537add46156bde4e9"),
    "ServerMachineDataset/train/machine-3-2.txt": (8106084, "7cabed178422f7772425c6cabc3c20a1f7dedc3ab2a950f90a9edfcef3b5b3e3"),
    "ServerMachineDataset/train/machine-3-3.txt": (8106426, "6bbad775c6ef6319abba08aaa6faa2befb2cd570f9db85b80413ae6fdf1047a4"),
    "ServerMachineDataset/train/machine-3-4.txt": (8100954, "a27a88c5d96c3384e07776dd2ced9956f7ea78b1070b87786352bc6024129d72"),
    "ServerMachineDataset/train/machine-3-5.txt": (8101980, "7eb4f157d5aace0f5758c8035a4cc90445fc0d3ae59c57b1bf00d7e62c363bba"),
    "ServerMachineDataset/train/machine-3-6.txt": (9824292, "88b8164dccfe67704e83c0919aa40bf1d4b8d682aff0b947d4cdd1ec4f900b84"),
    "ServerMachineDataset/train/machine-3-7.txt": (9817110, "5eb1f16e62c30eb498e968b2c6da3e8f60c8367e264f771245a970362d7d8574"),
    "ServerMachineDataset/train/machine-3-8.txt": (9816426, "414ba622ae70118948a3940009ce4e90580b494ea07f9e03893c26e102edd855"),
    "ServerMachineDataset/train/machine-3-9.txt": (9819846, "7896b57b65da1d48ee992ba128fb914ae7e6d2bef8ea4ed8df039657fc017468"),
}


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def r6(v):
    return None if v is None else round(v, 6)


def clamp(x):
    return max(0.0, min(100.0, x))


def mean(vals):
    vals = list(vals)
    return math.fsum(vals) / len(vals) if vals else None


# ---------------------------------------------------------------- data access

def download_archive(cache_dir=CACHE_DIR):
    os.makedirs(cache_dir, exist_ok=True)
    dest = os.path.join(cache_dir, ARCHIVE_NAME)
    tmp = dest + ".part"
    req = urllib.request.Request(ARCHIVE_URL, headers={"User-Agent": "aq-smd-validation/" + __version__})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)
    return dest


class RawSource:
    """Reads ServerMachineDataset files from the pinned zip or an extracted copy."""

    def __init__(self, kind, path):
        self.kind = kind
        self.path = path
        self.zf = zipfile.ZipFile(path) if kind == "zip" else None
        if self.zf:
            self.names = self.zf.namelist()
        else:
            self.names = []
            for root, _, files in os.walk(path):
                for f in files:
                    self.names.append(os.path.relpath(os.path.join(root, f), path).replace(os.sep, "/"))
        self.index = {}
        for n in self.names:
            k = n.find("ServerMachineDataset/")
            if k >= 0 and not n.endswith("/"):
                self.index[n[k:]] = n

    def read(self, rel):
        name = self.index[rel]
        if self.zf:
            return self.zf.read(name)
        with open(os.path.join(self.path, name), "rb") as f:
            return f.read()

    def checked(self, rel):
        if rel not in self.index:
            raise FileNotFoundError("missing " + rel)
        raw = self.read(rel)
        size, digest = FILE_MANIFEST[rel]
        if len(raw) != size or sha256_bytes(raw) != digest:
            raise ValueError("hash or size mismatch for " + rel)
        return raw


def locate_raw(data_dir=None, cache_dir=CACHE_DIR, allow_download=True):
    if data_dir:
        if os.path.isfile(data_dir):
            return "zip", data_dir
        if os.path.isdir(data_dir):
            z = os.path.join(data_dir, ARCHIVE_NAME)
            if os.path.isfile(z):
                return "zip", z
            return "dir", data_dir
        raise FileNotFoundError("no SMD archive or folder at " + data_dir)
    cached = os.path.join(cache_dir, ARCHIVE_NAME)
    if os.path.isfile(cached):
        return "zip", cached
    clone = os.path.join(cache_dir, "OmniAnomaly")
    if os.path.isdir(os.path.join(clone, "ServerMachineDataset")):
        return "dir", clone
    if allow_download:
        return "zip", download_archive(cache_dir)
    raise FileNotFoundError("SMD archive not cached and downloads disabled")


def parse_matrix(raw, name):
    rows = []
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if line:
            vals = [float(x) for x in line.split(",")]
            if len(vals) != N_METRICS:
                raise ValueError("expected %d columns in %s" % (N_METRICS, name))
            rows.append(vals)
    return rows


def parse_labels(raw):
    return [int(x) for x in raw.decode("utf-8").split()]


def parse_interpretation(raw):
    out = []
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rng, dims = line.split(":")
        a, b = rng.split("-")
        # interpretation ranges are written with an exclusive end; convert to inclusive.
        out.append({"start": int(a), "end": int(b) - 1,
                    "dims": sorted(int(d) for d in dims.split(",") if d.strip())})
    return out


def segments_of(lab):
    segs = []
    start = None
    for i, v in enumerate(lab + [0]):
        if v == 1 and start is None:
            start = i
        if v == 0 and start is not None:
            segs.append((start, i - 1))
            start = None
    return segs


def unlabeled_runs(lab):
    runs = []
    cur = None
    for i in range(len(lab) + 1):
        if i < len(lab) and not lab[i]:
            if cur is None:
                cur = i
        elif cur is not None:
            runs.append((cur, i - cur))
            cur = None
    return runs


def match_normal(lab, length):
    """Earliest TEST segment of the same length with no labeled anomaly sample."""
    n = len(lab)
    for s in range(0, n - length + 1):
        if not any(lab[s:s + length]):
            return s, length, False
    runs = unlabeled_runs(lab)
    if not runs:
        raise ValueError("no unlabeled samples to match")
    best = max(r[1] for r in runs)
    s = min(r[0] for r in runs if r[1] == best)
    return s, best, True


def post_indices(lab, end_exclusive, length):
    out = []
    i = end_exclusive
    while i < len(lab) and len(out) < length and not lab[i]:
        out.append(i)
        i += 1
    return out


def window_features(outm, exm, s, length, lab):
    idx = range(s, s + length)
    departed = [j for j in range(N_METRICS) if any(outm[t][j] for t in idx)]
    any_out = sum(1 for t in idx if any(outm[t]))
    size = math.fsum(max(exm[t]) for t in idx) / length
    groups = sorted(g for g, cols in GROUPS.items() if any(j in cols for j in departed))
    post = post_indices(lab, s + length, length)
    post_inside = None
    if post:
        post_inside = sum(1 for t in post if not any(outm[t])) / len(post)
    return {
        "start": s,
        "length": length,
        "departed_metrics": [j + 1 for j in departed],
        "departed_count": len(departed),
        "outside_time_fraction": r6(any_out / length),
        "inside_time_fraction": r6(1.0 - any_out / length),
        "mean_max_normalized_excess": r6(size),
        "departed_groups": groups,
        "post_samples": len(post),
        "post_inside_fraction": r6(post_inside),
    }


def derive_from_raw(kind, path):
    if kind == "zip":
        if os.path.getsize(path) != ARCHIVE_BYTES or sha256_file(path) != ARCHIVE_SHA256:
            raise ValueError("SMD archive hash or size mismatch for %s" % path)
    src = RawSource(kind, path)
    missing = [rel for rel in FILE_MANIFEST if rel not in src.index]
    if missing:
        raise FileNotFoundError("missing SMD files: %s" % ", ".join(missing[:5]))
    machines = sorted(rel.split("/")[-1][:-4] for rel in FILE_MANIFEST
                      if rel.startswith("ServerMachineDataset/train/"))
    out_machines = []
    for m in machines:
        train = parse_matrix(src.checked("ServerMachineDataset/train/%s.txt" % m), m)
        test = parse_matrix(src.checked("ServerMachineDataset/test/%s.txt" % m), m)
        lab = parse_labels(src.checked("ServerMachineDataset/test_label/%s.txt" % m))
        interp = parse_interpretation(src.checked("ServerMachineDataset/interpretation_label/%s.txt" % m))
        if len(lab) != len(test):
            raise ValueError("label length mismatch for " + m)
        lo = [min(r[j] for r in train) for j in range(N_METRICS)]
        hi = [max(r[j] for r in train) for j in range(N_METRICS)]
        scale = [max(hi[j] - lo[j], SCALE_FLOOR) for j in range(N_METRICS)]
        outm = []
        exm = []
        for row in test:
            o = []
            e = []
            for j in range(N_METRICS):
                d = max(0.0, lo[j] - row[j], row[j] - hi[j])
                o.append(d > 0.0)
                e.append(d / scale[j])
            outm.append(o)
            exm.append(e)
        test_inside = sum(1 for o in outm if not any(o)) / len(outm)
        normal_idx = [t for t in range(len(test)) if not lab[t]]
        normal_inside = (sum(1 for t in normal_idx if not any(outm[t])) / len(normal_idx)) if normal_idx else None
        segs = []
        for a, b in segments_of(lab):
            L = b - a + 1
            ms, ml, short = match_normal(lab, L)
            rows = [r for r in interp if r["start"] == a]
            nested = [r for r in interp if r["start"] != a and r["start"] <= b and r["end"] >= a]
            dims = sorted(set(d for r in rows for d in r["dims"])) if rows else None
            segs.append({
                "start": a,
                "end": b,
                "length": L,
                "anomaly": window_features(outm, exm, a, L, lab),
                "matched_normal": dict(window_features(outm, exm, ms, ml, lab), shortened=short),
                "interpretation_dims": dims,
                "interpretation_nested_rows": len(nested),
            })
        out_machines.append({
            "machine": m,
            "group": m.split("-")[1],
            "train_samples": len(train),
            "test_samples": len(test),
            "anomaly_samples": sum(lab),
            "train_envelope": [[lo[j], hi[j]] for j in range(N_METRICS)],
            "train_constant_metrics": [j + 1 for j in range(N_METRICS) if hi[j] == lo[j]],
            "test_inside_fraction": r6(test_inside),
            "test_unlabeled_inside_fraction": r6(normal_inside),
            "interpretation_rows": len(interp),
            "segments": segs,
        })
    return {
        "dataset": DATASET_NAME,
        "derived_from": {
            "repo_url": REPO_URL,
            "commit": REPO_COMMIT,
            "archive_url": ARCHIVE_URL,
            "archive_bytes": ARCHIVE_BYTES,
            "archive_sha256": ARCHIVE_SHA256,
            "files": {k: {"bytes": v[0], "sha256": v[1]} for k, v in sorted(FILE_MANIFEST.items())},
        },
        "machines": out_machines,
    }


def load_derived(path):
    with open(path) as f:
        d = json.load(f)
    src = d["derived_from"]
    if src["commit"] != REPO_COMMIT or src["archive_sha256"] != ARCHIVE_SHA256:
        raise ValueError("derived table was not built from the pinned SMD source")
    files = {k: (v["bytes"], v["sha256"]) for k, v in src["files"].items()}
    if files != FILE_MANIFEST:
        raise ValueError("derived table file manifest does not match the pinned SMD files")
    return d


# ---------------------------------------------------------------- scoring

MAPPING = {
    "scope": "Server-level monitoring metrics. Each machine has 38 metrics sampled once per minute. "
             "The TRAIN split (first half) is used only to fit the normal envelope; the TEST split "
             "(second half) is scored. Nothing records operator actions, repairs or restarts.",
    "envelope": "For each machine and each metric, the normal envelope is [min, max] of that metric in the "
                "TRAIN split. A TEST value is outside when it is below the train minimum or above the train "
                "maximum. Normalised excess = distance outside / scale, scale = max(train max - train min, "
                "%.2f). A TEST minute is 'inside the envelope' when all 38 metrics are inside." % SCALE_FLOOR,
    "metric_groups": {
        "source": METRIC_NAMES_SOURCE,
        "cpu": [METRIC_NAMES[j] for j in GROUPS["cpu"]],
        "memory": [METRIC_NAMES[j] for j in GROUPS["memory"]],
        "disk": [METRIC_NAMES[j] for j in GROUPS["disk"]],
        "network": [METRIC_NAMES[j] for j in GROUPS["network"]],
        "note": "si/so (swap in/out) are grouped with memory. The grouping only affects Diversity.",
    },
    "units": {
        "machine": "One of the 28 machines. Failure detection, Containment, Recovery and Diversity are the "
                   "means over its labeled anomaly segments; Useful function is the share of all TEST minutes "
                   "inside the envelope.",
        "anomaly_segment": "One contiguous run of TEST minutes labeled anomalous in test_label.",
        "matched_normal_window": "The earliest TEST segment of the same machine and the same length that "
                                 "contains no labeled anomaly minute (as in the NASA validation). If no "
                                 "unlabeled run is that long, the longest unlabeled run is used and flagged "
                                 "as shortened.",
        "length_split": "SMD has no point/contextual class labels. Segments of at most %d minutes are "
                        "reported as point-like (short); longer segments as long." % POINT_LIKE_MAX_LEN,
    },
    "failure_detection": {
        "weight": 18,
        "status": "observed (metric-level proxy)",
        "proxy": "How many of the 38 metrics leave the train envelope at least once during the window. "
                 "Fewer departing metrics = higher score. The interpretation labels are NOT used as input; "
                 "they are used only afterwards to check which metrics departed.",
        "formula": "100 * (1 - departed_metrics / 38). Machine: mean over its anomaly segments.",
    },
    "containment": {
        "weight": 12,
        "status": "observed (metric-level proxy)",
        "proxy": "How long and how far the excursion outside the train envelope runs.",
        "formula": "100 * exp(-(outside_time_fraction + mean_max_normalized_excess)). outside_time_fraction = "
                   "share of window minutes with any metric outside; mean_max_normalized_excess = mean over "
                   "window minutes of the largest normalised excess among the 38 metrics. Machine: mean over "
                   "its anomaly segments.",
    },
    "recovery": {
        "weight": 22,
        "status": "observed (metric-level proxy)",
        "proxy": "Whether the machine returns to the envelope after the window.",
        "formula": "100 * (share of post-window minutes inside the envelope). The post-window starts right "
                   "after the window and lasts up to one window length, stopping before the next labeled "
                   "anomaly or the end of the TEST split. If no post-window minute exists, the neutral "
                   "default %.0f is used and flagged. Machine: mean over its anomaly segments that have a "
                   "post-window." % NOT_OBSERVABLE_DEFAULT,
    },
    "diversity_independence": {
        "weight": 18,
        "status": "observed (behaviour: cascade across metric groups)",
        "proxy": "Whether departures stay within one subsystem group (CPU, memory, disk, network) or spread "
                 "across groups. This is observed behaviour, not data-collection setup.",
        "formula": "g = number of groups with at least one departed metric in the window. 100 if g <= 1; "
                   "otherwise 100 * (4 - g) / 3 (2 groups 66.67, 3 groups 33.33, 4 groups 0). Machine: mean "
                   "over its anomaly segments.",
    },
    "collective_learning": {
        "weight": 16,
        "status": "not observable",
        "proxy": "The metrics have no record of learning from earlier incidents.",
        "formula": "Neutral default %.0f (above the 35 threshold, so it cannot trigger the safeguard and does "
                   "not claim the dimension is healthy)." % NOT_OBSERVABLE_DEFAULT,
    },
    "useful_function": {
        "weight": 14,
        "status": "observed (metric-level proxy)",
        "proxy": "Machine: share of all TEST minutes inside the envelope. Window: share of that window's "
                 "minutes inside the envelope.",
        "formula": "100 * (share of minutes inside the envelope)",
    },
    "notes": [
        "Interpretation labels give the dimensions that contributed to each anomaly. They are used only "
        "for evaluation (overlap with the metrics that left the envelope), never as a scoring input.",
        "Interpretation ranges are written with an exclusive end. Two labeled segments (machine-1-3 "
        "18460-18470 and machine-3-2 12139-12142) have no interpretation row; some rows are nested inside "
        "a larger segment and are counted separately.",
        "Some metrics are constant in TRAIN for some machines (for example total_mem on all 28 machines); "
        "any later change in such a metric counts as outside the envelope.",
        "Evidence Confidence is reported separately and never multiplied into AQ.",
    ],
}


def window_scores(f):
    fd = 100.0 * (1.0 - f["departed_count"] / N_METRICS)
    cont = 100.0 * math.exp(-(f["outside_time_fraction"] + f["mean_max_normalized_excess"]))
    rec = NOT_OBSERVABLE_DEFAULT if f["post_inside_fraction"] is None else 100.0 * f["post_inside_fraction"]
    g = len(f["departed_groups"])
    div = 100.0 if g <= 1 else 100.0 * (4 - g) / 3.0
    useful = 100.0 * f["inside_time_fraction"]
    s = {"failure_detection": fd, "containment": cont, "recovery": rec,
         "diversity_independence": div, "collective_learning": NOT_OBSERVABLE_DEFAULT,
         "useful_function": useful}
    return {k: round(clamp(v), 2) for k, v in s.items()}


def aq_record(scores):
    aq = aq_formula.compute_aq(scores)
    below = [aq_formula.LABELS[k] for k in aq_formula.DIMENSIONS if scores[k] < aq_formula.BOTTLENECK_THRESHOLD]
    return {
        "dimension_scores": {aq_formula.LABELS[k]: scores[k] for k in aq_formula.DIMENSIONS},
        "dimensions_below_35": below,
        "linear_aq": aq["linear_aq"],
        "bottleneck_adjusted_aq": aq["bottleneck_adjusted_aq"],
        "linear_minus_adjusted": round(aq["linear_aq"] - aq["bottleneck_adjusted_aq"], 2),
        "bottleneck_triggered": aq["bottleneck_triggered"],
        "bottleneck_alert": aq["bottleneck_alert"],
        "band_from_adjusted": aq["band"],
        "band_from_linear_only": aq_formula.band_for(aq["linear_aq"], aq["linear_aq"], False),
    }


def score_window(f, normal=False):
    rec = {
        "start": f["start"],
        "length": f["length"],
        "departed_count": f["departed_count"],
        "departed_metrics": f["departed_metrics"],
        "departed_groups": f["departed_groups"],
        "outside_time_fraction": f["outside_time_fraction"],
        "inside_time_fraction": f["inside_time_fraction"],
        "mean_max_normalized_excess": f["mean_max_normalized_excess"],
        "post_samples": f["post_samples"],
        "post_inside_fraction": f["post_inside_fraction"],
        "recovery_observable": f["post_inside_fraction"] is not None,
    }
    if normal:
        rec["shortened"] = f["shortened"]
    out = {"features": rec}
    out.update(aq_record(window_scores(f)))
    return out


def dims_list(unit):
    return [unit["dimension_scores"][aq_formula.LABELS[k]] for k in aq_formula.DIMENSIONS]


def summarize(units, id_key):
    if not units:
        return {"units": 0}
    trig = [u for u in units if u["bottleneck_triggered"]]
    hidden = [u for u in trig if u["linear_aq"] >= 70]
    by_dim = {}
    for u in units:
        for d in u["dimensions_below_35"]:
            by_dim[d] = by_dim.get(d, 0) + 1
    weakest = {}
    for u in trig:
        k = u["bottleneck_alert"].split(" (")[0]
        weakest[k] = weakest.get(k, 0) + 1
    bands_adj, bands_lin = {}, {}
    for u in units:
        bands_adj[u["band_from_adjusted"]] = bands_adj.get(u["band_from_adjusted"], 0) + 1
        bands_lin[u["band_from_linear_only"]] = bands_lin.get(u["band_from_linear_only"], 0) + 1
    return {
        "units": len(units),
        "mean_linear_aq": round(mean(u["linear_aq"] for u in units), 2),
        "mean_bottleneck_adjusted_aq": round(mean(u["bottleneck_adjusted_aq"] for u in units), 2),
        "bottleneck_triggered": len(trig),
        "linear_aq_at_least_70": sum(1 for u in units if u["linear_aq"] >= 70),
        "linear_aq_at_least_70_but_bottleneck_triggered": len(hidden),
        "hidden_risk_units": [u[id_key] for u in hidden],
        "units_with_dimension_below_35": dict(sorted(by_dim.items())),
        "safeguard_trigger_dimension": dict(sorted(weakest.items())),
        "mean_dimension_scores": {aq_formula.LABELS[k]: round(mean(u["dimension_scores"][aq_formula.LABELS[k]]
                                                                  for u in units), 2)
                                  for k in aq_formula.DIMENSIONS},
        "bands_if_linear_only": dict(sorted(bands_lin.items())),
        "bands_with_bottleneck_safeguard": dict(sorted(bands_adj.items())),
    }


def wilson(k, n, z=1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def rate_block(k, n):
    if n <= 0:
        return {"count": k, "total": n}
    p, lo, hi = wilson(k, n)
    return {"count": k, "total": n, "rate_pct": round(100.0 * p, 2),
            "wilson_95_low_pct": round(100.0 * lo, 2), "wilson_95_high_pct": round(100.0 * hi, 2),
            "wilson_95_half_width_points": round(100.0 * (hi - lo) / 2.0, 2)}


def detection_block(pairs):
    if not pairs:
        return {"pairs": 0}
    det = sum(1 for a, _ in pairs if a["bottleneck_triggered"])
    fa = sum(1 for _, n in pairs if n["bottleneck_triggered"])
    n = len(pairs)
    adj_gap = mean(x["bottleneck_adjusted_aq"] for _, x in pairs) - mean(a["bottleneck_adjusted_aq"] for a, _ in pairs)
    lin_gap = mean(x["linear_aq"] for _, x in pairs) - mean(a["linear_aq"] for a, _ in pairs)
    return {
        "pairs": n,
        "detection_safeguard_on_anomaly_segments": rate_block(det, n),
        "false_alarms_safeguard_on_matched_normal_windows": rate_block(fa, n),
        "anomaly_segments_with_any_metric_outside_envelope": rate_block(
            sum(1 for a, _ in pairs if a["features"]["departed_count"] > 0), n),
        "matched_normal_windows_with_any_metric_outside_envelope": rate_block(
            sum(1 for _, x in pairs if x["features"]["departed_count"] > 0), n),
        "mean_linear_aq_anomaly": round(mean(a["linear_aq"] for a, _ in pairs), 2),
        "mean_linear_aq_normal": round(mean(x["linear_aq"] for _, x in pairs), 2),
        "mean_adjusted_aq_anomaly": round(mean(a["bottleneck_adjusted_aq"] for a, _ in pairs), 2),
        "mean_adjusted_aq_normal": round(mean(x["bottleneck_adjusted_aq"] for _, x in pairs), 2),
        "gap_normal_minus_anomaly_adjusted": round(adj_gap, 2),
        "gap_normal_minus_anomaly_linear": round(lin_gap, 2),
        "adjusted_gap_minus_linear_gap": round(adj_gap - lin_gap, 2),
        "hidden_risk_anomaly_segments": sum(1 for a, _ in pairs if a["linear_aq"] >= 70 and a["bottleneck_triggered"]),
        "hidden_risk_matched_normal_windows": sum(1 for _, x in pairs if x["linear_aq"] >= 70 and x["bottleneck_triggered"]),
    }


def interpretation_eval(windows):
    """Evaluation only: compare metrics that left the envelope with the interpretation labels."""
    with_label = [w for w in windows if w["interpretation_dims"] is not None]
    dep_total = 0
    dep_in_label = 0
    lab_total = 0
    lab_departed = 0
    any_overlap = 0
    with_dep = 0
    group_agree = 0
    group_compared = 0
    per_group_label = {g: 0 for g in GROUPS}
    per_group_departed = {g: 0 for g in GROUPS}
    for w in with_label:
        lab = set(w["interpretation_dims"])
        dep = set(w["anomaly_segment"]["features"]["departed_metrics"])
        dep_total += len(dep)
        dep_in_label += len(dep & lab)
        lab_total += len(lab)
        lab_departed += len(dep & lab)
        if dep:
            with_dep += 1
            if dep & lab:
                any_overlap += 1
        lg = set(g for g, cols in GROUPS.items() if any((j - 1) in cols for j in lab))
        dg = set(w["anomaly_segment"]["features"]["departed_groups"])
        for g in lg:
            per_group_label[g] += 1
        for g in dg:
            per_group_departed[g] += 1
        if dg:
            group_compared += 1
            if dg <= lg:
                group_agree += 1
    return {
        "note": "Interpretation labels are used only here, for evaluation. Dimension numbers are 1-based columns.",
        "anomaly_segments": len(windows),
        "segments_with_interpretation_row_at_same_start": len(with_label),
        "segments_without_interpretation_row": len(windows) - len(with_label),
        "departed_metric_instances": dep_total,
        "departed_metric_instances_listed_in_interpretation": dep_in_label,
        "precision_departed_metrics_in_interpretation": rate_block(dep_in_label, dep_total),
        "interpretation_metric_instances": lab_total,
        "interpretation_metric_instances_that_left_envelope": lab_departed,
        "recall_interpretation_metrics_left_envelope": rate_block(lab_departed, lab_total),
        "segments_with_departures": with_dep,
        "segments_with_departures_overlapping_interpretation": rate_block(any_overlap, with_dep),
        "segments_with_departed_groups_all_in_interpretation_groups": rate_block(group_agree, group_compared),
        "segments_listing_group_in_interpretation": dict(sorted(per_group_label.items())),
        "segments_with_departure_in_group": dict(sorted(per_group_departed.items())),
    }


def exempt_block(units):
    """v1.0 safeguard vs diversity_setup_exempt (Diversity ignored by the safeguard)."""
    idx = aq_formula.DIMENSIONS.index("diversity_independence")
    out = {}
    for name, ex in (("v1_0", None), ("v1_0_diversity_setup_exempt", idx)):
        flagged = {1: 0, 0: 0}
        totals = {1: 0, 0: 0}
        scores = {1: [], 0: []}
        hidden = {1: 0, 0: 0}
        for u in units:
            d = u["dims"]
            y = u["label"]
            m = min(d) if ex is None else min(d[i] for i in range(6) if i != ex)
            lin = h2h.score_vector(d, [aq_formula.WEIGHTS[k] for k in aq_formula.DIMENSIONS])
            adj = lodo.adjusted_score(d, [aq_formula.WEIGHTS[k] for k in aq_formula.DIMENSIONS],
                                      aq_formula.BOTTLENECK_THRESHOLD, aq_formula.BOTTLENECK_SLOPE, exempt_idx=ex)
            totals[y] += 1
            scores[y].append(adj)
            if m < aq_formula.BOTTLENECK_THRESHOLD:
                flagged[y] += 1
                if round(lin, 2) >= 70:
                    hidden[y] += 1
        out[name] = {
            "detection": rate_block(flagged[1], totals[1]),
            "false_alarms": rate_block(flagged[0], totals[0]),
            "mean_adjusted_anomaly": round(mean(scores[1]), 2),
            "mean_adjusted_normal": round(mean(scores[0]), 2),
            "adjusted_gap_normal_minus_anomaly": round(mean(scores[0]) - mean(scores[1]), 2),
            "hidden_risk_anomaly": hidden[1],
            "hidden_risk_normal": hidden[0],
        }
    labels = [u["label"] for u in units]
    a = [lodo.adjusted_score(u["dims"], [aq_formula.WEIGHTS[k] for k in aq_formula.DIMENSIONS],
                             aq_formula.BOTTLENECK_THRESHOLD, aq_formula.BOTTLENECK_SLOPE, exempt_idx=None)
         for u in units]
    b = [lodo.adjusted_score(u["dims"], [aq_formula.WEIGHTS[k] for k in aq_formula.DIMENSIONS],
                             aq_formula.BOTTLENECK_THRESHOLD, aq_formula.BOTTLENECK_SLOPE, exempt_idx=idx)
         for u in units]
    out["roc_auc_v1_0"] = round(h2h.roc_auc_lower_riskier(a, labels), 4)
    out["roc_auc_diversity_setup_exempt"] = round(h2h.roc_auc_lower_riskier(b, labels), 4)
    out["note"] = ("On SMD, Diversity measures whether departures cascade across metric groups, which is "
                   "behaviour, not data-collection setup. The exemption is reported for comparison only; "
                   "it is not indicated for this dataset.")
    return out


def build_report(derived, loaded_from):
    machines = []
    windows = []
    for m in derived["machines"]:
        seg_scores = [score_window(s["anomaly"]) for s in m["segments"]]
        det = mean(u["dimension_scores"]["Failure detection"] for u in seg_scores)
        cont = mean(u["dimension_scores"]["Containment"] for u in seg_scores)
        recs = [u["dimension_scores"]["Recovery"] for u in seg_scores if u["features"]["recovery_observable"]]
        rec = mean(recs) if recs else NOT_OBSERVABLE_DEFAULT
        div = mean(u["dimension_scores"]["Diversity & independence"] for u in seg_scores)
        useful = 100.0 * m["test_inside_fraction"]
        s = {"failure_detection": det, "containment": cont, "recovery": rec,
             "diversity_independence": div, "collective_learning": NOT_OBSERVABLE_DEFAULT,
             "useful_function": useful}
        s = {k: round(clamp(v), 2) for k, v in s.items()}
        mu = {
            "machine": m["machine"],
            "machine_group": m["group"],
            "train_samples": m["train_samples"],
            "test_samples": m["test_samples"],
            "anomaly_samples": m["anomaly_samples"],
            "anomaly_sample_share_pct": round(100.0 * m["anomaly_samples"] / m["test_samples"], 2),
            "anomaly_segments": len(m["segments"]),
            "train_constant_metrics": m["train_constant_metrics"],
            "test_inside_fraction": m["test_inside_fraction"],
            "test_unlabeled_inside_fraction": m["test_unlabeled_inside_fraction"],
        }
        mu.update(aq_record(s))
        machines.append(mu)
        for seg, sw in zip(m["segments"], seg_scores):
            nw = score_window(seg["matched_normal"], normal=True)
            windows.append({
                "window_id": "%s:%d-%d" % (m["machine"], seg["start"], seg["end"]),
                "machine": m["machine"],
                "machine_group": m["group"],
                "length": seg["length"],
                "length_class": "point_like" if seg["length"] <= POINT_LIKE_MAX_LEN else "long",
                "interpretation_dims": seg["interpretation_dims"],
                "interpretation_nested_rows": seg["interpretation_nested_rows"],
                "anomaly_segment": sw,
                "matched_normal_window": nw,
            })
    machines.sort(key=lambda x: x["machine"])
    windows.sort(key=lambda w: (w["machine"], w["anomaly_segment"]["features"]["start"]))

    pairs = [(w["anomaly_segment"], w["matched_normal_window"]) for w in windows]
    det = {"all": detection_block(pairs)}
    for k in ("point_like", "long"):
        det[k] = detection_block([(w["anomaly_segment"], w["matched_normal_window"]) for w in windows
                                  if w["length_class"] == k])
    for g in sorted(set(w["machine_group"] for w in windows)):
        det["machine_group_" + g] = detection_block([(w["anomaly_segment"], w["matched_normal_window"])
                                                    for w in windows if w["machine_group"] == g])
    stayed_inside = [(w["anomaly_segment"], w["matched_normal_window"]) for w in windows
                     if w["anomaly_segment"]["features"]["departed_count"] == 0]
    left = [(w["anomaly_segment"], w["matched_normal_window"]) for w in windows
            if w["anomaly_segment"]["features"]["departed_count"] > 0]
    det["anomaly_segments_that_stayed_inside_envelope"] = detection_block(stayed_inside)
    det["anomaly_segments_with_a_departure"] = detection_block(left)

    h2h_units = []
    for w in windows:
        h2h_units.append({"id": w["window_id"] + ":anomaly", "label": 1, "dims": dims_list(w["anomaly_segment"])})
        h2h_units.append({"id": w["window_id"] + ":normal", "label": 0, "dims": dims_list(w["matched_normal_window"])})
    head = h2h.evaluate_binary_dataset(
        "smd_windows", "SMD anomaly segments vs matched normal windows", "window",
        h2h_units, h2h.generate_random_weights(),
        note="Lower score = riskier. Bootstrap: %d stratified resamples, seed %d."
             % (h2h.BOOTSTRAP_RESAMPLES, h2h.BOOTSTRAP_SEED))
    head_split = {}
    for k in ("point_like", "long"):
        sub = []
        for w in windows:
            if w["length_class"] == k:
                sub.append({"id": w["window_id"] + ":anomaly", "label": 1, "dims": dims_list(w["anomaly_segment"])})
                sub.append({"id": w["window_id"] + ":normal", "label": 0, "dims": dims_list(w["matched_normal_window"])})
        head_split[k] = h2h.evaluate_binary_dataset("smd_windows_" + k, "SMD " + k, "window", sub,
                                                   h2h.generate_random_weights())

    by_group = {}
    for g in sorted(set(m["machine_group"] for m in machines)):
        by_group["machine_group_" + g] = summarize([m for m in machines if m["machine_group"] == g], "machine")

    src = derived["derived_from"]
    return {
        "title": "AQ Adjuster v1.0 - Server Machine Dataset (SMD) validation",
        "disclaimer": DISCLAIMER,
        "copyright": COPYRIGHT,
        "script_version": __version__,
        "formula": {
            "version": "AQ v" + aq_formula.V1_0_VERSION,
            "weights": {aq_formula.LABELS[k]: aq_formula.WEIGHTS[k] for k in aq_formula.DIMENSIONS},
            "bottleneck_threshold": aq_formula.BOTTLENECK_THRESHOLD,
            "bottleneck_slope": aq_formula.BOTTLENECK_SLOPE,
        },
        "source": {
            "dataset": DATASET_NAME,
            "repo_url": REPO_URL,
            "commit": src["commit"],
            "archive_url": src["archive_url"],
            "archive_bytes": src["archive_bytes"],
            "archive_sha256": src["archive_sha256"],
            "license": DATASET_LICENSE,
            "citation": DATASET_CITATION,
            "files_used": len(src["files"]),
            "files": src["files"],
            "loaded_from": loaded_from,
        },
        "mapping": MAPPING,
        "counts": {
            "machines": len(machines),
            "anomaly_segments": len(windows),
            "matched_normal_windows": len(windows),
            "point_like_segments": sum(1 for w in windows if w["length_class"] == "point_like"),
            "long_segments": sum(1 for w in windows if w["length_class"] == "long"),
            "shortened_matched_windows": sum(1 for w in windows if w["matched_normal_window"]["features"]["shortened"]),
            "train_samples": sum(m["train_samples"] for m in machines),
            "test_samples": sum(m["test_samples"] for m in machines),
            "anomaly_samples": sum(m["anomaly_samples"] for m in machines),
        },
        "machine_summary": summarize(machines, "machine"),
        "machine_summary_by_group": by_group,
        "anomaly_segment_summary": summarize(
            [dict(w["anomaly_segment"], window_id=w["window_id"]) for w in windows], "window_id"),
        "matched_normal_window_summary": summarize(
            [dict(w["matched_normal_window"], window_id=w["window_id"]) for w in windows], "window_id"),
        "window_detection_vs_false_alarms": det,
        "interpretation_label_evaluation": interpretation_eval(windows),
        "head_to_head_windows": head,
        "head_to_head_windows_by_length": head_split,
        "diversity_setup_exempt_comparison_windows": exempt_block(h2h_units),
        "machines": machines,
        "windows": windows,
    }


def dumps(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False) + "\n"


def print_summary(rep, out):
    print(DISCLAIMER)
    c = rep["counts"]
    print("SMD: %d machines, %d anomaly segments, %d matched normal windows"
          % (c["machines"], c["anomaly_segments"], c["matched_normal_windows"]))
    for k, v in rep["window_detection_vs_false_alarms"].items():
        if not v.get("pairs"):
            continue
        d = v["detection_safeguard_on_anomaly_segments"]
        f = v["false_alarms_safeguard_on_matched_normal_windows"]
        print("%-48s detection %d/%d (%.1f%%)  false alarms %d/%d (%.1f%%)  gap lin %.2f adj %.2f" % (
            k, d["count"], d["total"], d["rate_pct"], f["count"], f["total"], f["rate_pct"],
            v["gap_normal_minus_anomaly_linear"], v["gap_normal_minus_anomaly_adjusted"]))
    ms = rep["machine_summary"]
    print("Machines with safeguard: %d/%d; hidden-risk machines: %d" % (
        ms["bottleneck_triggered"], ms["units"], ms["linear_aq_at_least_70_but_bottleneck_triggered"]))
    for cid in ("aq_adjusted", "plain_average", "lowest_skill", "equal_weight_average"):
        cc = rep["head_to_head_windows"]["competitors"][cid]
        print("AUC %-22s %.4f (%.4f-%.4f)" % (cid, cc["roc_auc"], cc["roc_auc_ci95_low"], cc["roc_auc_ci95_high"]))
    print("Wrote", out)


def main(argv=None):
    p = argparse.ArgumentParser(description="AQ Adjuster SMD validation - " + COPYRIGHT)
    p.add_argument("--data-dir", help="offline pinned zip, or a folder holding the zip or ServerMachineDataset")
    p.add_argument("--derived", help="committed derived table (used when the raw data is not available)")
    p.add_argument("--write-derived", help="write the derived table built from the raw data")
    p.add_argument("--no-download", action="store_true", help="fail instead of downloading if not cached")
    p.add_argument("--out", default=DEFAULT_OUT)
    a = p.parse_args(argv)

    if a.derived:
        derived = load_derived(a.derived)
        loaded = {"kind": "derived", "path_basename": os.path.basename(a.derived)}
    else:
        try:
            kind, path = locate_raw(a.data_dir, allow_download=not a.no_download)
            derived = derive_from_raw(kind, path)
            loaded = {"kind": kind, "path_basename": os.path.basename(path.rstrip("/\\"))}
        except FileNotFoundError:
            if a.data_dir or not os.path.exists(DERIVED_PATH):
                raise
            derived = load_derived(DERIVED_PATH)
            loaded = {"kind": "derived", "path_basename": os.path.basename(DERIVED_PATH)}
    if a.write_derived:
        if loaded["kind"] == "derived":
            raise SystemExit("--write-derived needs the raw data")
        with open(a.write_derived, "w") as f:
            f.write(dumps(derived))
    rep = build_report(derived, loaded)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.write(dumps(rep))
    print_summary(rep, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
