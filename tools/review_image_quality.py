"""Prepare local image gallery or validate a dry-run exclusion proposal."""

import argparse

from fakeddit_v3.image_review import proposal, refresh_gallery, scan

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["scan", "proposal", "refresh"], default="scan")
    p.add_argument("--dataset", default="data/sources/fakeddit_v3/balanced_ctx77_quality_v33")
    p.add_argument("--support-plan")
    p.add_argument("--packet")
    p.add_argument("--decisions")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if args.stage == "refresh":
        if not args.packet:
            p.error("--packet required")
        print(refresh_gallery(args.packet, args.output))
    elif args.stage == "proposal":
        if not args.packet or not args.decisions:
            p.error("--packet and --decisions required")
        result = proposal(args.packet, args.decisions, args.output)
        print({k: v for k, v in result.items() if k not in {"keep_ids", "exclude_ids", "counts"}})
    else:
        print(scan(args.dataset, args.output, support_plan=args.support_plan))
