"""Small S3 helpers for infra/remote_round2.sh.

    python tools/round2_helpers.py clear-leases <bucket> <prefix> [<prefix> ...]
    python tools/round2_helpers.py complete <bucket> <todo-prefix> <done-prefix>   # exit 0 if every chunk is done
"""
import sys

import boto3


def keys(s3, bucket, prefix):
    return [o["Key"] for pg in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
            for o in pg.get("Contents", [])]


def main():
    cmd, bucket, *prefixes = sys.argv[1:]
    s3 = boto3.client("s3", region_name="us-east-1")
    if cmd == "clear-leases":
        n = 0
        for p in prefixes:
            for k in keys(s3, bucket, p):
                s3.delete_object(Bucket=bucket, Key=k)
                n += 1
        print(f"cleared {n} stale leases")
        return 0
    if cmd == "complete":
        names = lambda p: {k.rsplit("/", 1)[-1] for k in keys(s3, bucket, p) if k.endswith(".parquet")}  # noqa: E731
        todo, done = names(prefixes[0]), names(prefixes[1])
        print(f"{len(todo & done)}/{len(todo)} chunks done")
        return 0 if todo and todo <= done else 1
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    sys.exit(main())
