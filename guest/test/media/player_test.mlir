// media/player: the disk / decode / present pipeline on the video case
// (virtio-gpu, a store disk and virtio-sound).  The fixtures
// (media/avi_test.mlir, media/codec/gif_anim_test.mlir) are stored as
// objects and played from the store; a recording presenter hashes every
// presented frame (FNV-1a 64 of its words) and also shows it on the
// display.  Checks: every frame from the start position is presented or
// dropped exactly once, presentation is in order, each presented frame has
// the right pixels, the final frame is always presented; forced overload
// (10000 x real time) drops frames yet still presents the final frame
// with its exact pixels (for the GIF: after drops that only composited,
// so the canvas stayed reference-consistent); a seek presents from the
// frame at the requested time after decoding from its key frame; with
// audio the sound device drives the clock (observations reach the
// timeline).  test_video_command runs the shell command, then holds its
// last frame on screen for tools/screendump_check.py ("video: held").
// test_video_planar (gpu-gl, gpu-venus: the compositor renders on the GPU,
// virgl or Venus) plays the
// MJPEG AVI and the MPEG-1 stream from memory through the display
// presenter at twice their size: each frame goes to the compositor as a
// planar Y'CbCr image on the video output's image layer, which the GPU
// converts and scales (media/videowin.mlir);
// every frame must be presented or dropped and the last presented.
// test_video_fullscreen (video: CPU renderer; gpu-gl: GPU renderer) holds
// the display's fullscreen path and plays from memory with VP_FULLSCREEN
// at twice the track's size: the GIF on the CPU renderer (the presenter's
// area scaler writes straight into the back surface's backing), the
// MJPEG AVI on the GPU (each planar picture drawn by pipeline 7 straight
// into the back render target).  Every frame must be presented or
// dropped, the last presented, and every presented frame must have
// reached scanout without composition (compositor_stats' fullscreen
// count grows by the presented count).  On the CPU the expected last
// frame (the windowed pipeline's frame at that size, through a capturing
// presenter, centered on black) is hashed like the compositor's digest
// and printed as "fullscreen: expect WxH sha256 <hex>"; the test holds
// the frame 3 s ("video: fullscreen held") for tools/screendump_check.py
// fullscreen, which matches the screen, the compositor's "fullscreen:
// presented" digest and (video case) the expected one; then it releases
// the display, which composes the scene again.
// Each test returns 0 or the number of the first failed check.
module {
  llvm.mlir.global external constant @vfx_mjpeg_avi() : !llvm.array<19178 x i8>
  llvm.mlir.global external constant @vfx_legacy_avi() : !llvm.array<9124 x i8>
  llvm.mlir.global external constant @vfx_dispose_gif() : !llvm.array<461 x i8>
  // ffmpeg -f lavfi -i testsrc=size=32x32:rate=25 -frames:v 12
  //   -c:v mpeg1video -g 6 -bf 2 -flags +cgop -sc_threshold 1000000000
  //   -q:v 8 -f mpeg m1.mpg (system stream, I B B P B B ... in closed GOPs)
  llvm.mlir.global internal constant @vfx_m1("\00\00\01\BA!\00\01\00\01\C33g\00\00\01\BB\00\09\C33g\00!\FF\E0\E0\E6\00\00\01\E0\07\DF1\00\03{\B1\11\00\03_\91\00\00\01\B3\02\00 \13\FF\FF\E0\18\00\00\01\B8\00\08\00@\00\00\01\00\00\0F\FF\F8\00\00\01\01C\F0\C0\0B\C0BP\0E\B1H}\C3[\FC\87;s\92\93vWa\EC\AB\A4\01\A0\09\80\A1x\B2Y005\99\89hBX\F0'\BB\07_H\00\D4\07a\A0;\00~\01\9F/\80\E04\06\C8\CBl\80\CE\94m\9F\F6v~\CA\1B\FF\BEP\01p\22~\00\88\8B}X\03\90\1D\90\D0\82R\0BI[\18\8F\D0\EB\C7\B0\99\93HH\02\85\80hY];\80\9F\81^CZ\92\03dd\15\98\E6B\FE\17\FD\FDd\03@\13\81P\D1\A4\B2hil\CCK-)gp'\FDp\02\F0\07\C1\A4\C2\90M+$\B2b\14\94\9AWK0\D63\FC\AE\CC\EA\E6Z@.\04O\C0\11\11o\85\93\00t\18\02\12\10\0E\C8A\B9\D0\1A\8C\8Es\E7v\F9\F7\C3wZ;+\E7\BF'\00r\05\09\88H\D4\06\14\8F\8DB2\07\0E\13\E4C!\96L@\06\05\14\DB\00\EF\00\EF\13U\9C\B00\9C\92\9F\9E\11\DD\85\7F\00\00\00\01\02C\F5\00;\0C,\98\00\FC\02\F4\17\9B\F2\1FI\FB\84\17\D2Z:\87\A3\EEG\BEB\01p\22~\00\88\8Bz\B0\07 \0C\80w\D3\93\92\19\DD\FE\CE\97P\08\98\9Fl\01\D0\03\E2h\15+\92\92\18\10\CE\FD&\80\8A\ED\00z\00\F8\07I!\00\DD !ANa+\F5\A9N\E2\AC\80\A1a\80\18\F0\13 4\BC\03\A4\80\98\06\FB\A3\84\FF\C8y\DB\B3\0Cm\9F\0F\BFb\01p\22~\00\88\8B|\10\04\C1\A5\10\83\00\A8i}\90R\06\A7\B7\EC\84d\FF\DB?8u\F4`\07\00\0F\C9\99\09@\C0\DF\F6\C7lh\08\C5W\00\EC\01\98\0E\80\A1k\C1\A9\DC\EE\8D\8C`&\94so\0C\03P\0B\C0vM&\81\82h\08\12\05\1C\EF\CB\DCr\D9\85]@\0F\C3\03v\012HEp*P\0C\00-\E3P\AC\9CM\E3\1C\07\8D\D5\87\87@\00\00\01\00\00\D7\FF\F8\80\00\00\01\01B\81\00hi\98\E1\CEO|bz 4O=\84\B6\80\07\E0DY\9B\0D\88\80D\83\00\0E\1C\05\EE9\AA\05\00\1C\B4\07@\07AG'\F2\5C\007\14\CA\1E`\E8\07\C04\80~ \82\1E\A3\8E\F0\00\00\01\02B\81\80\89<<y\C7\E7ew\D2\11\9B\BA\80\5C\B6\1E\22u\80\0E\9C\9F:\85\80qa\EB\0F\13\88\A7\B9\DD\8E\F5\03\81\10\16\B3\1C\DF\C9J]\0C@\172\80\D0\00\FA`\1F\8E'v\A5\8E\E7\1E\14y\E4\F7u\B1\E9h\00\00\01\00\00_\FF\F8\88\00\00\01\01B\F3@\06\F0\07u`\00\00\01\02C\F8\C0=\FF\C0\CF\FE\03\F8\03\FB\FA\C0\07\E0\1B\C0\00\00\01\00\00\9F\FF\F8\88\00\00\01\01B\F3@\06\F0\07u`\00\00\01\02B\F2\CE\B0t\FF\80?\BF\AC\1A\7F\C8\B0\00\00\01\B3\02\00 \13\FF\FF\E0\18\00\00\01\B8\00\08\02@\00\00\01\00\00\0F\FF\F8\00\00\01\01C\F0\C0\0B\C0BP\0E\B1H}\C3[\FC\87;s\92\93vWa\EC\AB\A4\01\A0\09\80\A1x\B2Y005\99\89hBX\F0'\BB\07_H\00\D4\07a\A0;\00~\01\9F/\80\E04\06\C8\CBl\80\CE\94m\9F\F6v~\CA\1B\FF\BEP\01p\22~\00\88\8B}X\03\90\1D\90\D0\82R\0BI[\18\8F\D0\EB\C7\B0\99\93HH\02\85\80hY];\80\9F\81^CZ\92\03dd\15\98\E6B\FE\17\FD\FDd\03@\13\81P\D1\A4\B2hil\CCK-)gp'\FDp\02\F0\07\C1\A4\C2\90M+$\B2b\14\94\9AWK0\D63\FC\AE\CC\EA\E6Z@.\04O\C0\11\11o\85\93\00t\18\02\12\10\0E\C8A\B9\D0\1A\8C\8Es\E7v\F9\F7\C3wZ;+\E7\BF'\00r\05\09\88H\D4\06\14\8F\8DB2\07\0E\13\E4C!\96L@\06\05\14\DB\00\EF\00\EF\13U\9C\B00\9C\92\9F\9E\11\DD\85\7F\00\00\00\01\02C\F5\00;\0C,\98\00\FC\02\F4\17\9B\F2\1FI\FB\84\17\D2Z:\87\A3\EEG\BEB\01p\22~\00\88\8B{\10\0B\C0\17\00\EF\06\E2\C6\93;\BBgK\A8J6'\D7\10\80\1F\13@b\80,\90\C0\86w\E94B=\DC\00\E4\02\E0(\01`\0D\F8\08Q\9C\C2W=Jw\15s\01D\93\003\00:@hn\01\D1`&\01\BE\E8\FB\A7\FEC\CE\DD\98cl\F8}\FB\10\0B\81\13\F0\04D[\E0\80&\0D(\84\18\05CK\EC\82\905=\BFd#'\FE\D9\F9\C3\AF\A0\00\5C\00\EC\85\C3\12VA7\FC\C6 \00cl!\803\01\D0\0E\8B^\0DN\E7tl(\09\A5\1E\F0@N\01\88\0E\C8d\D00C\01\02@t\E7t\97\BA\94\B6l:\F4@\1F\94M\D8\04\C9!\06$\0A\94\03\0CC\E4\B4+'\13x\C7\01\E3ua\E1\D0\00\00\01\00\00\D7\FF\F8\80\00\00\01\01B\81\00hi\98\E1\CEO|bz 4O=\84\B6\80\07\E0DY\9B\0D\88\80D\83\00\0E\1C\05\EE9\AA\05\00\1C\B4\07@\07AG'\F2\5C\007\14\CA\1E`\E8\07\C04\80~ \82\1E\A3\8E\F0\00\00\01\02B\81\80\89<<y\C7\E7ew\D4\8C\C2\05q\0A\87\83 \09\B3\D8xq?\11Ow[\1D\EA\07\02 -f9\BF\92\9E73\00\D4\80:\1C%\CCP\0DGL\14O\03\ADY\C0\90\0F\F1\E0u\DDlzZ\00\00\01\00\00_\FF\F8\88\00\00\01\01B\F3@\06\F0\07u`\00\00\01\02C\F9\00{\FF\81\94\06\FE\B0i\FF'\BC\00\00\01\00\00\9F\FF\F8\88\00\00\01\01B\F3@\06\F0\07u`\00\00\01\02B\FCz\F5\83O\F9>\00\00\01\B3\02\00 \13\FF\FF\E0\18\00\00\01\B8\00\08\04@\00\00\01\00\00\0F\FF\F8\00\00\01\01C\F0\C0\0B\C0BP\0E\B1H}\C3[\FC\87;s\92\93vWa\EC\AB\A4\01\A0\09\80\A1x\B2Y005\99\89hBX\F0'\BB\07_H\00\D4\07a\A0;\00~\01\9F/\80\E04\06\C8\CBl\80\CE\94m\9F\F6v~\CA\1B\FF\BEP\01p\22~\00\88\8B}X\03\90\1D\90\D0\82R\0BI[\18\8F\D0\EB\C7\B0\99\93HH\02\85\80hY];\80\9F\81^CZ\92\03dd\15\98\E6B\FE\17\FD\FDd\03@\13\81P\D1\A4\B2hil\CCK-)gp'\FDp\02\F0\07\C1\A4\C2\90M+$\B2b\14\94\9AWK0\D63\FC\AE\CC\EA\E6Z@.\04O\C0\11\11o\85\93\00t\18\02\12\10\0E\C8A\B9\D0\1A\8C\8Es\E7v\F9\F7\C3wZ;+\E7\BF'\00r\05\09\88H\D4\06\14\8F\8DB2\07\0E\13\E4C!\96L@\06\05\14\DB\00\EF\00\EF\13U\9C\B00\9C\92\9F\9E\11\DD\85\7F\00\00\00\01\02C\F5\00;\0C,\98\00\FC\02\F4\17\9B\F2\1FI\FB\84\17\D2Z:\87\A3\EEG\BEB\01p\22~\00\88\8B{`\10\80,\01\88`i,i3\EE\ED\B2R\EA\12\8D\89\F0&\00\5C\1A\03\15\94\90\C0\86w\E9\22#\DE\80\03P\0B\80\A0\05\80d\00\ED\0B0\95\CFR\9D\C5\5Cd.B\00\CC\00\EB\06\93p\14,\04\C07\DC\AF\BA\7F\E4<\EB8cl\F8}\FB0\0B\81\13\F0\04D[\E0\80&\0D(\84\18\05CK\EC\82\905=\BFd#'\FE\D9\F9\C3\AFv\02\00\06\E4 \D2g\0C\C5\13_1\88\16\03\DB\A6C\00j\03\A0\1Dv\F85\00\00\01\BA!\00\03_\93\C33g\00\00\01\E0\0131\00\05\B1\11\11\00\05\5C\B1#]\BA6`\08R\8Eh\EB\E7\80v\01\88\0E\C0\A94\0C\01P\13$\06\0EwIy#\96\CD\87^\B8\05\E8!\82\10W&\10\92C(\06\18\87\C9h98\9A\9C\87\01\E3ua\E1\D0\00\00\01\00\00\D7\FF\F8\80\00\00\01\01B\81\00hi\98\E1\CEO|bz 4O=\84\B6\80\07\E0DY\9B\0D\88\80D\83\00\0E\1C\05\EE9\AA\05\00\1C\B4\07@\07AG'\F2\5C\007\14\CA\1E`\E8\07\C04\80~ \82\1E\A3\8E\F0\00\00\01\02B\81\80\89<<y\C7\E7ew\D4\8C\C7\9A\02\C3]D\F9\8F\14A\01|a8E\F18\06\BB9\05\CDc\BD@\E0D\05\AC\C77\F6XK1\8E`\F69\9F\98:\1C\01\F4F \11\EB8\00\F4\0E\BB\AD\8FK@\00\00\01\00\00_\FF\F8\88\00\00\01\01B\F3@\06\F0\07u`\00\00\01\02C\F8p=\FF\C0\D4\03\03\10\08}\FD`\E9\FE\F0\00\00\01\00\00\9F\FF\F8\88\00\00\01\01B\F3@\06\F0\07u`\00\00\01\02B\F2\E0\D4\03\03_\FD\FD`\E9\FE\ED\00\00\00\01\BE\06\B5\0F\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF\FF")
  llvm.mlir.global internal constant @w_m1head("video: mpeg1 32x32 12 frames 25.00 fps\0Avideo: presented \00")
  llvm.mlir.global internal constant @m_nostore("no store\00")
  llvm.mlir.global internal constant @m_held("video: held\0A\00")
  llvm.mlir.global internal constant @m_fsheld("video: fullscreen held\0A\00")
  llvm.mlir.global internal constant @m_expect("fullscreen: expect \00")
  llvm.mlir.global internal constant @m_x("x\00")
  llvm.mlir.global internal constant @m_sha(" sha256 \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global internal constant @hexd("0123456789abcdef")
  llvm.mlir.global internal constant @l_video("video \00")
  llvm.mlir.global internal constant @l_remux("video remux \00")
  llvm.mlir.global internal constant @w_gifhead("video: gif 16x12 5 frames 6.66 fps\0Avideo: presented \00")
  llvm.mlir.global internal constant @w_remux("video: remuxed avi/mjpeg 6 frames -> \00")
  llvm.mlir.global internal constant @w_r0head("video: r0mv/mjpeg 64x48 6 frames 10.00 fps\0Avideo: presented \00")
  llvm.mlir.global internal constant @mj_hash(dense<[-4528498497858329139, 2336987051640333217, -4445705262794661989, 4520512230210521898, -3942512688168616979, 8194567342769504866]> : tensor<6xi64>) : !llvm.array<6 x i64>
  llvm.mlir.global internal constant @lg_hash(dense<[-1886369071581329948, -7704258766911244506, 5077363083685940517]> : tensor<3xi64>) : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @ga_hash(dense<[6085564656548981973, -6799965370879055636, -1612532730297800001, -8501675854342291675, 2797081243292115478]> : tensor<5xi64>) : !llvm.array<5 x i64>
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  llvm.func @msrc_store(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @video_open(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @video_track_free(!llvm.ptr)
  llvm.func @video_info(!llvm.ptr, !llvm.ptr)
  llvm.func @compositor_ycbcr_gpu() -> i1
  llvm.func @compositor_fullscreen(i64) -> i64
  llvm.func @compositor_stats(!llvm.ptr) -> i64
  llvm.func @compositor_surface_size(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sha256_init(!llvm.ptr)
  llvm.func @sha256_update(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @sha256_final(!llvm.ptr, !llvm.ptr)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @putu64(i64)
  llvm.func @r0mv_write(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @m1v_new(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @m1v_next(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @m1v_free(!llvm.ptr)
  llvm.func @video_play(!llvm.ptr, !llvm.ptr, i64, i64, f64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @compositor_start() -> i64
  llvm.func @screen_show_words(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @snd_available() -> i1
  llvm.func @fnv1a64(!llvm.ptr, i64) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @t_fail(!llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }

  // Recorder (36 x i64): [0] frames recorded, [1..17) frame numbers,
  // [17..33) pixel hashes, [33] ns each present takes (a slow display).
  func.func private @record(%rec: !llvm.ptr, %px: !llvm.ptr, %w: i64, %h: i64, %i: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c0 = arith.constant 0 : i64
    %k = func.call @ld(%rec, %c0) : (!llvm.ptr, i64) -> i64
    %n = arith.muli %w, %h : i64
    %b = arith.muli %n, %c4 : i64
    %hv = llvm.call @fnv1a64(%px, %b) : (!llvm.ptr, i64) -> i64
    %room = arith.cmpi ult, %k, %c16 : i64
    scf.if %room {
      %ki = arith.addi %k, %c1 : i64
      %kh = arith.addi %k, %c17 : i64
      func.call @st(%rec, %ki, %i) : (!llvm.ptr, i64, i64) -> ()
      func.call @st(%rec, %kh, %hv) : (!llvm.ptr, i64, i64) -> ()
    }
    %k1 = arith.addi %k, %c1 : i64
    func.call @st(%rec, %c0, %k1) : (!llvm.ptr, i64, i64) -> ()
    %nt = llvm.mlir.zero : !llvm.ptr
    %r = llvm.call @screen_show_words(%px, %w, %h, %nt) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %c33 = arith.constant 33 : i64
    %slow = func.call @ld(%rec, %c33) : (!llvm.ptr, i64) -> i64
    %wait = arith.cmpi sgt, %slow, %c0 : i64
    scf.if %wait {
      %sl = llvm.call @sleep_ns(%slow) : (i64) -> i1
    }
    return %r : i64
  }

  // Stores buf, plays it at native size w x h through the recorder and
  // checks the result against hashes (n frames, presentation from frame
  // first on).  stats (9 x i64) receives video_play's; slow ns per present.
  // Codes base + 0..6.
  func.func private @play(%acc0: i64, %st: !llvm.ptr, %buf: !llvm.ptr, %len: i64, %w: i64, %h: i64, %rate: f64,
                          %from: i64, %audio: i1, %hashes: !llvm.ptr, %n: i64, %first: i64, %stats: !llvm.ptr,
                          %slow: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %id = llvm.call @obj_create(%st, %c0, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r = func.call @play_id(%acc0, %st, %id, %w, %h, %rate, %from, %audio, %hashes, %n, %first, %stats, %slow, %base) : (i64, !llvm.ptr, i64, i64, i64, f64, i64, i1, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %d = llvm.call @obj_delete(%st, %id) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }

  // @play on stored object id.
  func.func private @play_id(%acc0: i64, %st: !llvm.ptr, %id: i64, %w: i64, %h: i64, %rate: f64,
                             %from: i64, %audio: i1, %hashes: !llvm.ptr, %n: i64, %first: i64, %stats: !llvm.ptr,
                             %slow: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c33 = arith.constant 33 : i64
    %ssz = layout.size @msrc
    %src = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rec = llvm.alloca %c1 x !llvm.array<36 x i64> : (i64) -> !llvm.ptr
    func.call @st(%rec, %c0, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%rec, %c33, %slow) : (!llvm.ptr, i64, i64) -> ()
    %rs = llvm.call @msrc_store(%src, %st, %id) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ro = llvm.call @video_open(%src, %tp) : (!llvm.ptr, !llvm.ptr) -> i64
    %e = arith.ori %rs, %ro : i64
    %a1 = func.call @t_expect_eq(%acc0, %e, %c0, %base) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %ok, ^play, ^ret(%a1 : i64)
  ^play:
    %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    %fn = work.fn_addr @record
    %aflags = arith.extui %audio : i1 to i64
    %rp = llvm.call @video_play(%t, %src, %w, %h, %rate, %from, %aflags, %fn, %rec, %stats) : (!llvm.ptr, !llvm.ptr, i64, i64, f64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %b1 = arith.addi %base, %c1 : i64
    %a2 = func.call @t_expect_eq(%a1, %rp, %c0, %b1) : (i64, i64, i64, i64) -> i64
    %pres = func.call @ld(%stats, %c0) : (!llvm.ptr, i64) -> i64
    %drop = func.call @ld(%stats, %c1) : (!llvm.ptr, i64) -> i64
    %lastp = func.call @ld(%stats, %c5) : (!llvm.ptr, i64) -> i64
    %sum = arith.addi %pres, %drop : i64
    %want = arith.subi %n, %first : i64
    %b2 = arith.addi %base, %c2 : i64
    %a3 = func.call @t_expect_eq(%a2, %sum, %want, %b2) : (i64, i64, i64, i64) -> i64
    %last = arith.subi %n, %c1 : i64
    %b3 = arith.addi %base, %c3 : i64
    %a4 = func.call @t_expect_eq(%a3, %lastp, %last, %b3) : (i64, i64, i64, i64) -> i64
    %k = func.call @ld(%rec, %c0) : (!llvm.ptr, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %k, %pres, %b3) : (i64, i64, i64, i64) -> i64
    // In order from `first`, each with its frame's pixels.
    %kk = arith.minui %k, %c16 : i64
    %b4 = arith.addi %base, %c4 : i64
    %b5 = arith.addi %base, %c5 : i64
    %r:2 = scf.for %j = %c0 to %kk step %c1 iter_args(%acc = %a5, %prev = %first) -> (i64, i64) : i64 {
      %ji = arith.addi %j, %c1 : i64
      %jh = arith.addi %j, %c17 : i64
      %fi = func.call @ld(%rec, %ji) : (!llvm.ptr, i64) -> i64
      %hv = func.call @ld(%rec, %jh) : (!llvm.ptr, i64) -> i64
      %isfirst = arith.cmpi eq, %j, %c0 : i64
      %gt = arith.cmpi sgt, %fi, %prev : i64
      %ge = arith.cmpi sge, %fi, %prev : i64
      %order = arith.select %isfirst, %ge, %gt : i1
      %inr = arith.cmpi ult, %fi, %n : i64
      %okf = arith.andi %order, %inr : i1
      %x1 = func.call @t_expect(%acc, %okf, %b4) : (i64, i1, i64) -> i64
      %fic = arith.minui %fi, %last : i64
      %wh = func.call @ld(%hashes, %fic) : (!llvm.ptr, i64) -> i64
      %x2 = func.call @t_expect_eq(%x1, %hv, %wh, %b5) : (i64, i64, i64, i64) -> i64
      scf.yield %x2, %fi : i64, i64
    }
    llvm.call @video_track_free(%t) : (!llvm.ptr) -> ()
    cf.br ^ret(%r#0 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // The store and a running compositor; 0, or a failure code.
  func.func private @setup() -> (i64, !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %ebusy = arith.constant -16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^nostore, ^comp
  ^nostore:
    %m = llvm.mlir.addressof @m_nostore : !llvm.ptr
    %f = llvm.call @t_fail(%m) : (!llvm.ptr) -> i64
    return %f, %null : i64, !llvm.ptr
  ^comp:
    %r = llvm.call @compositor_start() : () -> i64
    %ok0 = arith.cmpi eq, %r, %c0 : i64
    %ok1 = arith.cmpi eq, %r, %ebusy : i64
    %ok = arith.ori %ok0, %ok1 : i1
    %c99 = arith.constant 99 : i64
    %res = arith.select %ok, %c0, %c99 : i64
    return %res, %st : i64, !llvm.ptr
  }

  func.func @test_video_play() -> i64 attributes {test.cases = "video"} {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %c9 = arith.constant 9 : i64
    %one = arith.constant 1.0 : f64
    %f = arith.constant false
    %s0, %st = func.call @setup() : () -> (i64, !llvm.ptr)
    %bad = arith.cmpi ne, %s0, %c0 : i64
    cf.cond_br %bad, ^ret(%s0 : i64), ^run
  ^run:
    %stats = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %mj = llvm.mlir.addressof @vfx_mjpeg_avi : !llvm.ptr
    %mjl = arith.constant 19178 : i64
    %mh = llvm.mlir.addressof @mj_hash : !llvm.ptr
    %a1 = func.call @play(%c0, %st, %mj, %mjl, %c64, %c48, %one, %c0, %f, %mh, %c6, %c0, %stats, %c0, %c0) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, f64, i64, i1, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %gf = llvm.mlir.addressof @vfx_dispose_gif : !llvm.ptr
    %gfl = arith.constant 461 : i64
    %gh = llvm.mlir.addressof @ga_hash : !llvm.ptr
    %a2 = func.call @play(%a1, %st, %gf, %gfl, %c16, %c12, %one, %c0, %f, %gh, %c5, %c0, %stats, %c0, %c10) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, f64, i64, i1, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%a2 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // 10000 x real time on a display taking 2 ms per present: frame periods
  // of 10 us cannot be met, so frames are dropped (MJPEG decodes skipped,
  // GIF frames only composited), and the final frame is still presented
  // with exact pixels.
  func.func @test_video_overload() -> i64 attributes {test.cases = "video"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %fast = arith.constant 10000.0 : f64
    %ms2 = arith.constant 2000000 : i64
    %f = arith.constant false
    %s0, %st = func.call @setup() : () -> (i64, !llvm.ptr)
    %bad = arith.cmpi ne, %s0, %c0 : i64
    cf.cond_br %bad, ^ret(%s0 : i64), ^run
  ^run:
    %stats = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %mj = llvm.mlir.addressof @vfx_mjpeg_avi : !llvm.ptr
    %mjl = arith.constant 19178 : i64
    %mh = llvm.mlir.addressof @mj_hash : !llvm.ptr
    %a1 = func.call @play(%c0, %st, %mj, %mjl, %c64, %c48, %fast, %c0, %f, %mh, %c6, %c0, %stats, %ms2, %c0) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, f64, i64, i1, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %d1 = func.call @ld(%stats, %c1) : (!llvm.ptr, i64) -> i64
    %dr1 = arith.cmpi sgt, %d1, %c0 : i64
    %a2 = func.call @t_expect(%a1, %dr1, %c7) : (i64, i1, i64) -> i64
    %gf = llvm.mlir.addressof @vfx_dispose_gif : !llvm.ptr
    %gfl = arith.constant 461 : i64
    %gh = llvm.mlir.addressof @ga_hash : !llvm.ptr
    %a3 = func.call @play(%a2, %st, %gf, %gfl, %c16, %c12, %fast, %c0, %f, %gh, %c5, %c0, %stats, %ms2, %c10) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, f64, i64, i1, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %d2 = func.call @ld(%stats, %c1) : (!llvm.ptr, i64) -> i64
    %dr2 = arith.cmpi sgt, %d2, %c0 : i64
    %a4 = func.call @t_expect(%a3, %dr2, %c17) : (i64, i1, i64) -> i64
    cf.br ^ret(%a4 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // From 350 ms: the GIF's frame 3 (pts 350 ms) and 4 are presented after
  // frames 0..2 rebuilt the canvas from key frame 0; then the legacy AVI
  // with its PCM audio leading the clock when a sound device is present.
  func.func @test_video_seek_audio() -> i64 attributes {test.cases = "video"} {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %ms350 = arith.constant 350000000 : i64
    %one = arith.constant 1.0 : f64
    %f = arith.constant false
    %t = arith.constant true
    %s0, %st = func.call @setup() : () -> (i64, !llvm.ptr)
    %bad = arith.cmpi ne, %s0, %c0 : i64
    cf.cond_br %bad, ^ret(%s0 : i64), ^run
  ^run:
    %stats = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %gf = llvm.mlir.addressof @vfx_dispose_gif : !llvm.ptr
    %gfl = arith.constant 461 : i64
    %gh = llvm.mlir.addressof @ga_hash : !llvm.ptr
    %a1 = func.call @play(%c0, %st, %gf, %gfl, %c16, %c12, %one, %ms350, %f, %gh, %c5, %c3, %stats, %c0, %c0) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, f64, i64, i1, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %lg = llvm.mlir.addressof @vfx_legacy_avi : !llvm.ptr
    %lgl = arith.constant 9124 : i64
    %lh = llvm.mlir.addressof @lg_hash : !llvm.ptr
    %a2 = func.call @play(%a1, %st, %lg, %lgl, %c32, %c24, %one, %c0, %t, %lh, %c3, %c0, %stats, %c0, %c10) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, f64, i64, i1, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %snd = llvm.call @snd_available() : () -> i1
    %obs = func.call @ld(%stats, %c6) : (!llvm.ptr, i64) -> i64
    %some = arith.cmpi sgt, %obs, %c0 : i64
    %nosnd = arith.xori %snd, %t : i1
    %okobs = arith.ori %nosnd, %some : i1
    %a3 = func.call @t_expect(%a2, %okobs, %c17) : (i64, i1, i64) -> i64
    cf.br ^ret(%a3 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // MPEG-1 (system stream, 12 pictures at 25 Hz): the reference is
  // m1v_next's own sequential decode of every picture, so the check is
  // that the pipeline shows the right picture for each display index.
  // Normal speed; 10000 x speed on a 2 ms display, where late pictures go
  // through m1v_next's drop count (B pictures skipped, references decoded
  // unconverted) and the final picture still matches; from 200 ms (display
  // index 5); the r0mv remux played back; the shell command.
  func.func @test_video_mpeg1() -> i64 attributes {test.cases = "video"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c20 = arith.constant 20 : i64
    %c30 = arith.constant 30 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %c64 = arith.constant 64 : i64
    %c1024 = arith.constant 1024 : i64
    %c4096 = arith.constant 4096 : i64
    %ms2 = arith.constant 2000000 : i64
    %ms200 = arith.constant 200000000 : i64
    %one = arith.constant 1.0 : f64
    %fast = arith.constant 10000.0 : f64
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %s0, %st = func.call @setup() : () -> (i64, !llvm.ptr)
    %bad = arith.cmpi ne, %s0, %c0 : i64
    cf.cond_br %bad, ^ret(%s0 : i64), ^ref
  ^ref:
    %buf = llvm.mlir.addressof @vfx_m1 : !llvm.ptr
    %len = arith.constant 4096 : i64
    %ref = llvm.alloca %c1 x !llvm.array<12 x i64> : (i64) -> !llvm.ptr
    %px = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %d = llvm.call @m1v_new(%buf, %len) : (!llvm.ptr, i64) -> !llvm.ptr
    %dn = llvm.icmp "eq" %d, %null : !llvm.ptr
    cf.cond_br %dn, ^ret(%c1 : i64), ^decode
  ^decode:
    %cnt = scf.for %i = %c0 to %c12 step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %r = llvm.call @m1v_next(%d, %px, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %r, %c0 : i64
      %in = arith.cmpi ult, %r, %c12 : i64
      %use = arith.andi %ok, %in : i1
      scf.if %use {
        %hv = llvm.call @fnv1a64(%px, %c4096) : (!llvm.ptr, i64) -> i64
        func.call @st(%ref, %r, %hv) : (!llvm.ptr, i64, i64) -> ()
      }
      %k1 = arith.addi %k, %c1 : i64
      %kk = arith.select %use, %k1, %k : i64
      scf.yield %kk : i64
    }
    %end = llvm.call @m1v_next(%d, %px, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @m1v_free(%d) : (!llvm.ptr) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %a1 = func.call @t_expect_eq(%c0, %cnt, %c12, %c2) : (i64, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %end, %cm1, %c2) : (i64, i64, i64, i64) -> i64
    %stats = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %a3 = func.call @play(%a2, %st, %buf, %len, %c32, %c32, %one, %c0, %f, %ref, %c12, %c0, %stats, %c0, %c10) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, f64, i64, i1, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %a4 = func.call @play(%a3, %st, %buf, %len, %c32, %c32, %fast, %c0, %f, %ref, %c12, %c0, %stats, %ms2, %c20) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, f64, i64, i1, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    %dr = func.call @ld(%stats, %c1) : (!llvm.ptr, i64) -> i64
    %some = arith.cmpi sgt, %dr, %c0 : i64
    %c27 = arith.constant 27 : i64
    %a5 = func.call @t_expect(%a4, %some, %c27) : (i64, i1, i64) -> i64
    %a6 = func.call @play(%a5, %st, %buf, %len, %c32, %c32, %one, %ms200, %f, %ref, %c12, %c5, %stats, %c0, %c30) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, f64, i64, i1, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    // r0mv: remux, then play the new object.
    %ssz = layout.size @msrc
    %src = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %id = llvm.call @obj_create(%st, %c0, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rs = llvm.call @msrc_store(%src, %st, %id) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ro = llvm.call @video_open(%src, %tp) : (!llvm.ptr, !llvm.ptr) -> i64
    %e = arith.ori %rs, %ro : i64
    %c41 = arith.constant 41 : i64
    %a7 = func.call @t_expect_eq(%a6, %e, %c0, %c41) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %e, %c0 : i64
    cf.cond_br %ok, ^remux, ^ret(%a7 : i64)
  ^remux:
    %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    %rid = llvm.call @r0mv_write(%t, %src, %st, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    llvm.call @video_track_free(%t) : (!llvm.ptr) -> ()
    %wok = arith.cmpi sge, %rid, %c0 : i64
    %c42 = arith.constant 42 : i64
    %a8 = func.call @t_expect(%a7, %wok, %c42) : (i64, i1, i64) -> i64
    %c50 = arith.constant 50 : i64
    %a9 = func.call @play_id(%a8, %st, %rid, %c32, %c32, %one, %c0, %f, %ref, %c12, %c0, %stats, %c0, %c50) : (i64, !llvm.ptr, i64, i64, i64, f64, i64, i1, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
    // The shell command on the display.
    %line = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%c1024) : (i64) -> !llvm.ptr
    %lv = llvm.mlir.addressof @l_video : !llvm.ptr
    func.call @line(%line, %lv, %id) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %s1, %n1 = func.call @t_sh_capture(%line, %out, %c1024) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %c60 = arith.constant 60 : i64
    %a10 = func.call @t_expect_eq(%a9, %s1, %c0, %c60) : (i64, i64, i64, i64) -> i64
    %wm = llvm.mlir.addressof @w_m1head : !llvm.ptr
    %okm = func.call @starts(%out, %n1, %wm) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c61 = arith.constant 61 : i64
    %a11 = func.call @t_expect(%a10, %okm, %c61) : (i64, i1, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %d1 = llvm.call @obj_delete(%st, %id) : (!llvm.ptr, i64) -> i64
    %d2 = llvm.call @obj_delete(%st, %rid) : (!llvm.ptr, i64) -> i64
    cf.br ^ret(%a11 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // "<prefix><id>" NUL-terminated in line (64 bytes).
  func.func private @line(%line: !llvm.ptr, %prefix: !llvm.ptr, %id: i64) {
    %c10 = arith.constant 10 : i64
    %c32 = arith.constant 32 : i64
    %n = llvm.call @strlen(%prefix) : (!llvm.ptr) -> i64
    %m = llvm.call @memcpy(%line, %prefix, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p = llvm.getelementptr %line[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %k = llvm.call @fmt_u64(%p, %c32, %id, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    return
  }

  // Whether out[0, len) starts with the NUL-terminated want.
  func.func private @starts(%out: !llvm.ptr, %len: i64, %want: !llvm.ptr) -> i1 {
    %n = llvm.call @strlen(%want) : (!llvm.ptr) -> i64
    %fits = arith.cmpi uge, %len, %n : i64
    %r = scf.if %fits -> (i1) {
      %m = llvm.call @memcmp(%out, %want, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z = arith.constant 0 : i32
      %e = arith.cmpi eq, %m, %z : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func @test_video_command() -> i64 attributes {test.cases = "video"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %c1024 = arith.constant 1024 : i64
    %s0, %st = func.call @setup() : () -> (i64, !llvm.ptr)
    %bad = arith.cmpi ne, %s0, %c0 : i64
    cf.cond_br %bad, ^ret(%s0 : i64), ^run
  ^run:
    %gf = llvm.mlir.addressof @vfx_dispose_gif : !llvm.ptr
    %gfl = arith.constant 461 : i64
    %mj = llvm.mlir.addressof @vfx_mjpeg_avi : !llvm.ptr
    %mjl = arith.constant 19178 : i64
    %gid = llvm.call @obj_create(%st, %c0, %gf, %gfl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %aid = llvm.call @obj_create(%st, %c0, %mj, %mjl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %line = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%c1024) : (i64) -> !llvm.ptr
    // Remux the AVI and play the r0mv on the display (scaled to fit).
    %lr = llvm.mlir.addressof @l_remux : !llvm.ptr
    func.call @line(%line, %lr, %aid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %s1, %n1 = func.call @t_sh_capture(%line, %out, %c1024) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %a1 = func.call @t_expect_eq(%c0, %s1, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %wr = llvm.mlir.addressof @w_remux : !llvm.ptr
    %okr = func.call @starts(%out, %n1, %wr) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a2r = func.call @t_expect(%a1, %okr, %c2) : (i64, i1, i64) -> i64
    // The new object's id ends the line.
    %pl = llvm.call @strlen(%wr) : (!llvm.ptr) -> i64
    %dp = llvm.getelementptr %out[%pl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %dl0 = arith.subi %n1, %pl : i64
    %dl = arith.subi %dl0, %c1 : i64
    %ridp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %ridp : i64, !llvm.ptr
    %pe = llvm.call @sh_parse_u64(%dp, %dl, %ridp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %c5 = arith.constant 5 : i64
    %a2p = func.call @t_expect_eq(%a2r, %pe, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %rid = llvm.load %ridp : !llvm.ptr -> i64
    %lv0 = llvm.mlir.addressof @l_video : !llvm.ptr
    func.call @line(%line, %lv0, %rid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %s3, %n3 = func.call @t_sh_capture(%line, %out, %c1024) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %c6 = arith.constant 6 : i64
    %a2s = func.call @t_expect_eq(%a2p, %s3, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %w0 = llvm.mlir.addressof @w_r0head : !llvm.ptr
    %ok0 = func.call @starts(%out, %n3, %w0) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c7 = arith.constant 7 : i64
    %a2 = func.call @t_expect(%a2s, %ok0, %c7) : (i64, i1, i64) -> i64
    %d3 = llvm.call @obj_delete(%st, %rid) : (!llvm.ptr, i64) -> i64
    // Then the GIF, whose last frame stays on screen.
    %lv = llvm.mlir.addressof @l_video : !llvm.ptr
    func.call @line(%line, %lv, %gid) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %s2, %n2 = func.call @t_sh_capture(%line, %out, %c1024) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %a3 = func.call @t_expect_eq(%a2, %s2, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %wg = llvm.mlir.addressof @w_gifhead : !llvm.ptr
    %okg = func.call @starts(%out, %n2, %wg) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a4 = func.call @t_expect(%a3, %okg, %c4) : (i64, i1, i64) -> i64
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %d1 = llvm.call @obj_delete(%st, %gid) : (!llvm.ptr, i64) -> i64
    %d2 = llvm.call @obj_delete(%st, %aid) : (!llvm.ptr, i64) -> i64
    // Hold the frame for the screendump (tools/cases/video.sh).
    %settle = arith.constant 500000000 : i64
    %sl1 = llvm.call @sleep_ns(%settle) : (i64) -> i1
    %m = llvm.mlir.addressof @m_held : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %hold = arith.constant 3000000000 : i64
    %sl2 = llvm.call @sleep_ns(%hold) : (i64) -> i1
    cf.br ^ret(%a4 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // msrc reader over memory: obj is the buffer, size its length.
  func.func private @mem_read(%src: !llvm.ptr, %off: i64, %buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %base = layout.load %src, @msrc::@obj : !llvm.ptr -> !llvm.ptr
    %size = layout.load %src, @msrc::@size : !llvm.ptr -> i64
    %left0 = arith.subi %size, %off : i64
    %left = arith.maxsi %left0, %c0 : i64
    %k = arith.minsi %n, %left : i64
    %from = llvm.getelementptr %base[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%buf, %from, %k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %k : i64
  }

  // Plays the len-byte file at buf from memory through the display
  // presenter at twice its size with video_play's flags; acc0 or the
  // first failed check (base + 0..3).
  func.func private @play_display(%acc0: i64, %buf: !llvm.ptr, %len: i64, %flags: i64, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ssz = layout.size @msrc
    %src = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %fn = work.fn_addr @mem_read
    layout.store %fn, %src, @msrc::@read : !llvm.ptr, !llvm.ptr
    layout.store %len, %src, @msrc::@size : i64, !llvm.ptr
    layout.store %buf, %src, @msrc::@obj : !llvm.ptr, !llvm.ptr
    layout.store %c0, %src, @msrc::@id : i64, !llvm.ptr
    %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ro = llvm.call @video_open(%src, %tp) : (!llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%acc0, %ro, %c0, %base) : (i64, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %ro, %c0 : i64
    cf.cond_br %ok, ^play, ^ret(%a1 : i64)
  ^play:
    %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    %info = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    llvm.call @video_info(%t, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %w = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %n = func.call @ld(%info, %c4) : (!llvm.ptr, i64) -> i64
    %ow = arith.muli %w, %c2 : i64
    %oh = arith.muli %h, %c2 : i64
    %stats = llvm.alloca %c1 x !llvm.array<9 x i64> : (i64) -> !llvm.ptr
    %one = arith.constant 1.0 : f64
    %rp = llvm.call @video_play(%t, %src, %ow, %oh, %one, %c0, %flags, %null, %null, %stats) : (!llvm.ptr, !llvm.ptr, i64, i64, f64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %b1 = arith.addi %base, %c1 : i64
    %a2 = func.call @t_expect_eq(%a1, %rp, %c0, %b1) : (i64, i64, i64, i64) -> i64
    %pres = func.call @ld(%stats, %c0) : (!llvm.ptr, i64) -> i64
    %drop = func.call @ld(%stats, %c1) : (!llvm.ptr, i64) -> i64
    %lastp = func.call @ld(%stats, %c5) : (!llvm.ptr, i64) -> i64
    %sum = arith.addi %pres, %drop : i64
    %b2 = arith.addi %base, %c2 : i64
    %a3 = func.call @t_expect_eq(%a2, %sum, %n, %b2) : (i64, i64, i64, i64) -> i64
    %last = arith.subi %n, %c1 : i64
    %b3 = arith.addi %base, %c3 : i64
    %a4 = func.call @t_expect_eq(%a3, %lastp, %last, %b3) : (i64, i64, i64, i64) -> i64
    llvm.call @video_track_free(%t) : (!llvm.ptr) -> ()
    cf.br ^ret(%a4 : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  func.func @test_video_planar() -> i64 attributes {test.cases = "gpu-gl,gpu-venus"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c20 = arith.constant 20 : i64
    %gpu = llvm.call @compositor_ycbcr_gpu() : () -> i1
    %a0 = func.call @t_expect(%c0, %gpu, %c1) : (i64, i1, i64) -> i64
    %mj = llvm.mlir.addressof @vfx_mjpeg_avi : !llvm.ptr
    %mjl = arith.constant 19178 : i64
    %a1 = func.call @play_display(%a0, %mj, %mjl, %c0, %c10) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    %m1 = llvm.mlir.addressof @vfx_m1 : !llvm.ptr
    %m1l = arith.constant 4096 : i64
    %a2 = func.call @play_display(%a1, %m1, %m1l, %c0, %c20) : (i64, !llvm.ptr, i64, i64, i64) -> i64
    return %a2 : i64
  }

  // Presenter keeping the frame it is given (ctx: w * h words).
  func.func private @capture(%ctx: !llvm.ptr, %px: !llvm.ptr, %w: i64, %h: i64, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %n = arith.muli %w, %h : i64
    %b = arith.muli %n, %c4 : i64
    %m = llvm.call @memcpy(%ctx, %px, %b) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %c0 : i64
  }

  // Prints "fullscreen: expect WxH sha256 <hex>" for the W x H frame
  // holding the ow x oh words at px centered on black, hashed like the
  // compositor's frame digest (bytes B, G, R, 0 per pixel, row-major).
  func.func private @print_expect(%px: !llvm.ptr, %ow: i64, %oh: i64, %W: i64, %H: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c32 = arith.constant 32 : i64
    %rgb = arith.constant 16777215 : i32
    %rb = arith.muli %W, %c4 : i64
    %row = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
    %dx = arith.subi %W, %ow : i64
    %dy = arith.subi %H, %oh : i64
    %x0 = arith.divsi %dx, %c2 : i64
    %y0 = arith.divsi %dy, %c2 : i64
    %ctx = llvm.alloca %c1 x !llvm.array<112 x i8> : (i64) -> !llvm.ptr
    llvm.call @sha256_init(%ctx) : (!llvm.ptr) -> ()
    %z32 = arith.constant 0 : i32
    scf.for %y = %c0 to %H step %c1 : i64 {
      scf.for %x = %c0 to %W step %c1 : i64 {
        %ix = arith.subi %x, %x0 : i64
        %iy = arith.subi %y, %y0 : i64
        %a = arith.cmpi sge, %ix, %c0 : i64
        %b = arith.cmpi slt, %ix, %ow : i64
        %c = arith.cmpi sge, %iy, %c0 : i64
        %d = arith.cmpi slt, %iy, %oh : i64
        %ab = arith.andi %a, %b : i1
        %cd = arith.andi %c, %d : i1
        %in = arith.andi %ab, %cd : i1
        %ir = arith.muli %iy, %ow : i64
        %ii0 = arith.addi %ir, %ix : i64
        %ii = arith.select %in, %ii0, %c0 : i64
        %sp = llvm.getelementptr %px[%ii] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %sv = llvm.load %sp : !llvm.ptr -> i32
        %v0 = arith.select %in, %sv, %z32 : i32
        %v = arith.andi %v0, %rgb : i32
        %dp = llvm.getelementptr %row[%x] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v, %dp : i32, !llvm.ptr
      }
      llvm.call @sha256_update(%ctx, %row, %rb) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    %dg = llvm.alloca %c1 x !llvm.array<32 x i8> : (i64) -> !llvm.ptr
    llvm.call @sha256_final(%ctx, %dg) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @free(%row) : (!llvm.ptr) -> ()
    %hex = llvm.alloca %c1 x !llvm.array<65 x i8> : (i64) -> !llvm.ptr
    %digits = llvm.mlir.addressof @hexd : !llvm.ptr
    scf.for %i = %c0 to %c32 step %c1 : i64 {
      %bp = llvm.getelementptr %dg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %bp : !llvm.ptr -> i8
      %bv = arith.extui %b8 : i8 to i64
      %hi = arith.shrui %bv, %c4 : i64
      %lo = arith.andi %bv, %c15 : i64
      %hp = llvm.getelementptr %digits[%hi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lp = llvm.getelementptr %digits[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hc = llvm.load %hp : !llvm.ptr -> i8
      %lc = llvm.load %lp : !llvm.ptr -> i8
      %o = arith.muli %i, %c2 : i64
      %o1 = arith.addi %o, %c1 : i64
      %d0 = llvm.getelementptr %hex[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %d1 = llvm.getelementptr %hex[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %hc, %d0 : i8, !llvm.ptr
      llvm.store %lc, %d1 : i8, !llvm.ptr
    }
    %c64 = arith.constant 64 : i64
    %ep = llvm.getelementptr %hex[%c64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %z8 = arith.constant 0 : i8
    llvm.store %z8, %ep : i8, !llvm.ptr
    %m0 = llvm.mlir.addressof @m_expect : !llvm.ptr
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%W) : (i64) -> ()
    %mx = llvm.mlir.addressof @m_x : !llvm.ptr
    llvm.call @puts(%mx) : (!llvm.ptr) -> ()
    llvm.call @putu64(%H) : (i64) -> ()
    %ms = llvm.mlir.addressof @m_sha : !llvm.ptr
    llvm.call @puts(%ms) : (!llvm.ptr) -> ()
    llvm.call @puts(%hex) : (!llvm.ptr) -> ()
    %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    return
  }

  // compositor_stats word k.
  func.func private @cstat(%k: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %st = llvm.alloca %c1 x !llvm.array<6 x i64> : (i64) -> !llvm.ptr
    %r = llvm.call @compositor_stats(%st) : (!llvm.ptr) -> i64
    %v = func.call @ld(%st, %k) : (!llvm.ptr, i64) -> i64
    return %v : i64
  }

  // compositor_stats word k once it reached want, or its value after 5 s.
  func.func private @await_stat(%k: i64, %want: i64) -> i64 {
    %step = arith.constant 10000000 : i64
    %span = arith.constant 5000000000 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %end = arith.addi %t0, %span : i64
    %v0 = func.call @cstat(%k) : (i64) -> i64
    %v = scf.while (%cur = %v0) : (i64) -> i64 {
      %now = llvm.call @monotonic_ns() : () -> i64
      %early = arith.cmpi slt, %now, %end : i64
      %short = arith.cmpi slt, %cur, %want : i64
      %more = arith.andi %early, %short : i1
      scf.condition(%more) %cur : i64
    } do {
    ^bb0(%cur2: i64):
      %sl = llvm.call @sleep_ns(%step) : (i64) -> i1
      %n = func.call @cstat(%k) : (i64) -> i64
      scf.yield %n : i64
    }
    return %v : i64
  }

  func.func @test_video_fullscreen() -> i64 attributes {test.cases = "video,gpu-gl"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %ebusy = arith.constant -16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rs = llvm.call @compositor_start() : () -> i64
    %s0 = arith.cmpi eq, %rs, %c0 : i64
    %s1 = arith.cmpi eq, %rs, %ebusy : i64
    %up = arith.ori %s0, %s1 : i1
    %a0 = func.call @t_expect(%c0, %up, %c1) : (i64, i1, i64) -> i64
    %okup = arith.cmpi eq, %a0, %c0 : i64
    cf.cond_br %okup, ^open, ^ret(%a0 : i64)
  ^open:
    // The GPU renderer gets planar MJPEG, the CPU renderer the GIF.
    %gpu = llvm.call @compositor_ycbcr_gpu() : () -> i1
    %gf = llvm.mlir.addressof @vfx_dispose_gif : !llvm.ptr
    %gfl = arith.constant 461 : i64
    %mj = llvm.mlir.addressof @vfx_mjpeg_avi : !llvm.ptr
    %mjl = arith.constant 19178 : i64
    %buf = arith.select %gpu, %mj, %gf : !llvm.ptr
    %len = arith.select %gpu, %mjl, %gfl : i64
    %ssz = layout.size @msrc
    %src = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %fn = work.fn_addr @mem_read
    layout.store %fn, %src, @msrc::@read : !llvm.ptr, !llvm.ptr
    layout.store %len, %src, @msrc::@size : i64, !llvm.ptr
    layout.store %buf, %src, @msrc::@obj : !llvm.ptr, !llvm.ptr
    layout.store %c0, %src, @msrc::@id : i64, !llvm.ptr
    %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ro = llvm.call @video_open(%src, %tp) : (!llvm.ptr, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%a0, %ro, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %oko = arith.cmpi eq, %ro, %c0 : i64
    cf.cond_br %oko, ^size, ^ret(%a1 : i64)
  ^size:
    %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    %info = llvm.alloca %c1 x !llvm.array<8 x i64> : (i64) -> !llvm.ptr
    llvm.call @video_info(%t, %info) : (!llvm.ptr, !llvm.ptr) -> ()
    %w = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%info, %c3) : (!llvm.ptr, i64) -> i64
    %n = func.call @ld(%info, %c4) : (!llvm.ptr, i64) -> i64
    %ow = arith.muli %w, %c2 : i64
    %oh = arith.muli %h, %c2 : i64
    %wp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %hp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rz = llvm.call @compositor_surface_size(%wp, %hp) : (!llvm.ptr, !llvm.ptr) -> i64
    %W = llvm.load %wp : !llvm.ptr -> i64
    %H = llvm.load %hp : !llvm.ptr -> i64
    %stats = llvm.alloca %c1 x !llvm.array<9 x i64> : (i64) -> !llvm.ptr
    %one = arith.constant 1.0 : f64
    // On the CPU: the expected last frame from the windowed pipeline.
    %true = arith.constant true
    %cpu = arith.xori %gpu, %true : i1
    scf.if %cpu {
      %pn = arith.muli %ow, %oh : i64
      %pb = arith.muli %pn, %c4 : i64
      %cap = llvm.call @alloc_zeroed(%pb) : (i64) -> !llvm.ptr
      %cf = work.fn_addr @capture
      %rc = llvm.call @video_play(%t, %src, %ow, %oh, %one, %c0, %c0, %cf, %cap, %stats) : (!llvm.ptr, !llvm.ptr, i64, i64, f64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      func.call @print_expect(%cap, %ow, %oh, %W, %H) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      llvm.call @free(%cap) : (!llvm.ptr) -> ()
    }
    // Fullscreen playback.
    %fa = llvm.call @compositor_fullscreen(%c1) : (i64) -> i64
    %c6 = arith.constant 6 : i64
    %a2 = func.call @t_expect_eq(%a1, %fa, %c0, %c6) : (i64, i64, i64, i64) -> i64
    %again = llvm.call @compositor_fullscreen(%c1) : (i64) -> i64
    %c7 = arith.constant 7 : i64
    %a3 = func.call @t_expect_eq(%a2, %again, %ebusy, %c7) : (i64, i64, i64, i64) -> i64
    %b0 = func.call @cstat(%c5) : (i64) -> i64
    %vpf = layout.constant @VP_FULLSCREEN
    %rp = llvm.call @video_play(%t, %src, %ow, %oh, %one, %c0, %vpf, %null, %null, %stats) : (!llvm.ptr, !llvm.ptr, i64, i64, f64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %c8 = arith.constant 8 : i64
    %a4 = func.call @t_expect_eq(%a3, %rp, %c0, %c8) : (i64, i64, i64, i64) -> i64
    %pres = func.call @ld(%stats, %c0) : (!llvm.ptr, i64) -> i64
    %drop = func.call @ld(%stats, %c1) : (!llvm.ptr, i64) -> i64
    %lastp = func.call @ld(%stats, %c5) : (!llvm.ptr, i64) -> i64
    %sum = arith.addi %pres, %drop : i64
    %c9 = arith.constant 9 : i64
    %a5 = func.call @t_expect_eq(%a4, %sum, %n, %c9) : (i64, i64, i64, i64) -> i64
    %lastidx = arith.subi %n, %c1 : i64
    %c10 = arith.constant 10 : i64
    %a6 = func.call @t_expect_eq(%a5, %lastp, %lastidx, %c10) : (i64, i64, i64, i64) -> i64
    // Every presented frame is flipped without composition (the last one
    // at a tick after video_play returned): at most 5 s for the count.
    %want = arith.addi %b0, %pres : i64
    %b1 = func.call @await_stat(%c5, %want) : (i64, i64) -> i64
    %byp = arith.subi %b1, %b0 : i64
    %c11 = arith.constant 11 : i64
    %a7 = func.call @t_expect_eq(%a6, %byp, %pres, %c11) : (i64, i64, i64, i64) -> i64
    %m = llvm.mlir.addressof @m_fsheld : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %hold = arith.constant 3000000000 : i64
    %sl = llvm.call @sleep_ns(%hold) : (i64) -> i1
    // Back to composition: a later frame presents the scene.
    %p0 = func.call @cstat(%c0) : (i64) -> i64
    %fr = llvm.call @compositor_fullscreen(%c0) : (i64) -> i64
    %c12 = arith.constant 12 : i64
    %a8 = func.call @t_expect_eq(%a7, %fr, %c0, %c12) : (i64, i64, i64, i64) -> i64
    %p01 = arith.addi %p0, %c1 : i64
    %p1 = func.call @await_stat(%c0, %p01) : (i64, i64) -> i64
    %more = arith.cmpi ugt, %p1, %p0 : i64
    %c13 = arith.constant 13 : i64
    %a9 = func.call @t_expect(%a8, %more, %c13) : (i64, i1, i64) -> i64
    llvm.call @video_track_free(%t) : (!llvm.ptr) -> ()
    cf.br ^ret(%a9 : i64)
  ^ret(%x: i64):
    return %x : i64
  }
}
