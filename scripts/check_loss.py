"""Check training loss from TensorBoard events"""
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

path = sys.argv[1]
ea = EventAccumulator(path)
ea.Reload()
tags = ea.Tags().get("scalars", [])
print(f"Tags: {tags[:15]}")

if "train_loss_patches/total_loss" in tags:
    events = ea.Scalars("train_loss_patches/total_loss")
    print(f"Total loss events: {len(events)}")
    for e in events[::100]:
        print(f"  iter {e.step}: loss={e.value:.6f}")
    print(f"  ... last: iter {events[-1].step}: loss={events[-1].value:.6f}")

if "train_loss_patches/l1_loss" in tags:
    events = ea.Scalars("train_loss_patches/l1_loss")
    print(f"L1 loss events: {len(events)}")
    for e in events[::100]:
        print(f"  iter {e.step}: l1={e.value:.6f}")
    print(f"  ... last: iter {events[-1].step}: l1={events[-1].value:.6f}")

if "test" in str(tags):
    for t in tags:
        if "psnr" in t:
            events = ea.Scalars(t)
            print(f"{t}: {len(events)} events")
            for e in events:
                print(f"  iter {e.step}: {e.value:.2f}")
