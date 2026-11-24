"""Render in-sample demonstration progress videos; these are not policy rollouts."""
import argparse
import csv
import json
from pathlib import Path
import av
import h5py
import numpy as np
from PIL import Image, ImageDraw

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",required=True)
    args=p.parse_args()
    run=Path(args.run_dir)
    config=json.loads((run/"run_config.json").read_text())
    summary=json.loads(Path(config["processed_summary"]).read_text())
    rows=list(csv.DictReader((run/"fit/predictions.csv").open()))
    out=run/"demo_videos";out.mkdir(exist_ok=True)
    saved=[]
    with h5py.File(summary["source_hdf5"],"r") as source:
        for demo in ["demo_0","demo_25","demo_49"]:
            selected=[r for r in rows if r["demo_id"]==demo]
            path=out/(demo+".mp4")
            with av.open(str(path),"w") as container:
                stream=container.add_stream("libx264",rate=20)
                stream.width=512;stream.height=384;stream.pix_fmt="yuv420p"
                stream.options={"crf":"22"}
                for row in selected:
                    index=int(row["frame"])
                    canvas=Image.new("RGB",(512,384),(245,245,245))
                    draw=ImageDraw.Draw(canvas)
                    draw.text((8,6),f"Training demo {demo} | IN-SAMPLE | frame {index}",fill="black")
                    draw.text((8,23),"Agent view                         Wrist view",fill="black")
                    for col,key in enumerate(["agentview_rgb","eye_in_hand_rgb"]):
                        raw=source[f"data/{demo}/obs/{key}"][index]
                        # Display only: OpenGL rows flipped to upright video.
                        display=Image.fromarray(raw[::-1].copy()).resize((256,256))
                        canvas.paste(display,(col*256,44))
                    for j,(field,label,color) in enumerate([
                        ("linear_progress","Linear target",(40,100,220)),
                        ("predicted_progress","VFE estimate",(220,110,20))]):
                        value=float(row[field]);y=309+j*34
                        draw.text((8,y),f"{label}: {value:.3f}",fill=color)
                        draw.rectangle((175,y,500,y+17),fill=(220,220,220))
                        draw.rectangle((175,y,175+int(325*max(0,min(1,value))),y+17),fill=color)
                    for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(canvas),format="rgb24")):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            saved.append({"demo":demo,"frames":len(selected),"path":str(path),"bytes":path.stat().st_size})
    (out/"manifest.json").write_text(json.dumps({
        "type":"training demonstration visualization, not policy rollout",
        "display_only_vertical_flip":True,
        "model_inputs_unchanged":True,"fps":20,"videos":saved},indent=2)+"\n")
    print(json.dumps(saved))

if __name__=="__main__":
    main()
