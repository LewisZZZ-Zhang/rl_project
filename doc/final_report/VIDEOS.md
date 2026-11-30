# 正式实验视频

完整6000个双相机视频和逐步轨迹保存在145：`/data1/tz2668/projects/RL/ppo-report-clean/outputs/formal_v1/`。没有提交视频到Git。

本地Hub同步48段固定对照：所有6个条件统一使用seed2201、初态0（训练集合）和30（留出集合）、4个预定checkpoint。这个展示索引在实验完成后建立，按固定编号选择，不按成功与否筛选；它不能代表五seed平均成绩。

在最终报告页面的视频区可直接播放。每个条件的早期、中期和最终行为均保留；跨clip对照使用相同seed和初态。完整统计以50初态×5seed为准。

|条件|seed|checkpoint|初态|官方成功|动作步数|视频|
|---|---:|---:|---:|---|---:|---|
|A-close|2201|61440|0|是|160|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_close_seed2201/step61440/evaluation/state00.mp4)|
|A-close|2201|61440|30|是|67|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_close_seed2201/step61440/evaluation/state30.mp4)|
|A-close|2201|122880|0|是|26|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_close_seed2201/step122880/evaluation/state00.mp4)|
|A-close|2201|122880|30|是|27|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_close_seed2201/step122880/evaluation/state30.mp4)|
|A-close|2201|184320|0|是|21|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_close_seed2201/step184320/evaluation/state00.mp4)|
|A-close|2201|184320|30|是|19|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_close_seed2201/step184320/evaluation/state30.mp4)|
|A-close|2201|249856|0|是|18|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_close_seed2201/step249856/evaluation/state00.mp4)|
|A-close|2201|249856|30|是|18|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_close_seed2201/step249856/evaluation/state30.mp4)|
|A-open|2201|196608|0|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_open_seed2201/step196608/evaluation/state00.mp4)|
|A-open|2201|196608|30|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_open_seed2201/step196608/evaluation/state30.mp4)|
|A-open|2201|393216|0|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_open_seed2201/step393216/evaluation/state00.mp4)|
|A-open|2201|393216|30|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_open_seed2201/step393216/evaluation/state30.mp4)|
|A-open|2201|589824|0|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_open_seed2201/step589824/evaluation/state00.mp4)|
|A-open|2201|589824|30|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_open_seed2201/step589824/evaluation/state30.mp4)|
|A-open|2201|786432|0|是|37|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_open_seed2201/step786432/evaluation/state00.mp4)|
|A-open|2201|786432|30|是|34|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/a_open_seed2201/step786432/evaluation/state30.mp4)|
|B-close|2201|61440|0|是|38|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_close_seed2201/step61440/evaluation/state00.mp4)|
|B-close|2201|61440|30|是|47|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_close_seed2201/step61440/evaluation/state30.mp4)|
|B-close|2201|122880|0|是|31|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_close_seed2201/step122880/evaluation/state00.mp4)|
|B-close|2201|122880|30|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_close_seed2201/step122880/evaluation/state30.mp4)|
|B-close|2201|184320|0|是|29|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_close_seed2201/step184320/evaluation/state00.mp4)|
|B-close|2201|184320|30|是|208|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_close_seed2201/step184320/evaluation/state30.mp4)|
|B-close|2201|249856|0|是|20|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_close_seed2201/step249856/evaluation/state00.mp4)|
|B-close|2201|249856|30|是|32|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_close_seed2201/step249856/evaluation/state30.mp4)|
|B-open|2201|196608|0|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_open_seed2201/step196608/evaluation/state00.mp4)|
|B-open|2201|196608|30|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_open_seed2201/step196608/evaluation/state30.mp4)|
|B-open|2201|393216|0|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_open_seed2201/step393216/evaluation/state00.mp4)|
|B-open|2201|393216|30|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_open_seed2201/step393216/evaluation/state30.mp4)|
|B-open|2201|589824|0|是|62|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_open_seed2201/step589824/evaluation/state00.mp4)|
|B-open|2201|589824|30|是|47|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_open_seed2201/step589824/evaluation/state30.mp4)|
|B-open|2201|786432|0|是|351|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_open_seed2201/step786432/evaluation/state00.mp4)|
|B-open|2201|786432|30|是|44|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/b_open_seed2201/step786432/evaluation/state30.mp4)|
|C-close|2201|61440|0|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_close_seed2201/step61440/evaluation/state00.mp4)|
|C-close|2201|61440|30|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_close_seed2201/step61440/evaluation/state30.mp4)|
|C-close|2201|122880|0|是|27|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_close_seed2201/step122880/evaluation/state00.mp4)|
|C-close|2201|122880|30|是|34|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_close_seed2201/step122880/evaluation/state30.mp4)|
|C-close|2201|184320|0|是|17|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_close_seed2201/step184320/evaluation/state00.mp4)|
|C-close|2201|184320|30|是|24|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_close_seed2201/step184320/evaluation/state30.mp4)|
|C-close|2201|249856|0|是|31|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_close_seed2201/step249856/evaluation/state00.mp4)|
|C-close|2201|249856|30|是|24|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_close_seed2201/step249856/evaluation/state30.mp4)|
|C-open|2201|196608|0|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_open_seed2201/step196608/evaluation/state00.mp4)|
|C-open|2201|196608|30|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_open_seed2201/step196608/evaluation/state30.mp4)|
|C-open|2201|393216|0|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_open_seed2201/step393216/evaluation/state00.mp4)|
|C-open|2201|393216|30|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_open_seed2201/step393216/evaluation/state30.mp4)|
|C-open|2201|589824|0|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_open_seed2201/step589824/evaluation/state00.mp4)|
|C-open|2201|589824|30|是|45|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_open_seed2201/step589824/evaluation/state30.mp4)|
|C-open|2201|786432|0|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_open_seed2201/step786432/evaluation/state00.mp4)|
|C-open|2201|786432|30|否|400|[播放](http://localhost:8765/media/ppo-report/outputs/formal_v1/c_open_seed2201/step786432/evaluation/state30.mp4)|
