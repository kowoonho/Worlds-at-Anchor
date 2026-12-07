"""Fixed shapes of the released model: 320 x 576 frames, 49-frame chunks, Wan2.2-TI2V-5B VAE / DiT."""

# pixels / latents
H, W = 320, 576
CHUNK_FRAMES = 49                       # pixel frames per chunk; consecutive chunks share their boundary frame
LF = 13                                 # latent frames per chunk (causal VAE: latent 0 = pixel 0 alone, then 4 : 1)
LH, LW = H // 16, W // 16               # 20 x 36 VAE latent grid
LATENT_CH = 48

# DiT tokens (1 x 2 x 2 patch)
PX = 32                                 # one token = 32 x 32 pixels
TH, TW = LH // 2, LW // 2               # 10 x 18 tokens per latent frame
HW = TH * TW                            # 180
NA = 2                                  # agents
NH = 4                                  # history reference frames
N_TGT = LF * HW                         # 2340 target tokens per agent
L_TOT = NA * N_TGT + NH * HW + NA * HW  # 5760 = target1 | target2 | hist (4) | first1 | first2
NCAM = NA * LF                          # 26 target cameras (camera id = agent * LF + latent frame)

# cache windows: 97 samples per window, the target chunk is samples 48 .. 96
WINDOW = 97
TARGET_FRAMES = list(range(48, WINDOW, 4))   # cam2world rows of the 13 latent-aligned target frames
INIT_ROW = TARGET_FRAMES[0]                    # target latent frame 0 (the frame the chunk continues from)
DEPTH_CELL = 16                              # MapAnything depth grid: 16 px cells (20 x 36)

# conditioning
CAM12 = 12                              # 12-D camera pose vector [R | t / cam_scale] of the token's camera
TEXT_LEN, TEXT_DIM = 512, 4096          # umt5-xxl context

assert len(TARGET_FRAMES) == LF and L_TOT == 5760
