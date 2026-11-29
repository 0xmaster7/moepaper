"""Launch N spot workers with an EC2 Fleet that picks the spot pools least likely
to be interrupted, across ALL availability zones and many 32-vCPU types.

launch_spot.sh takes the first type that has capacity, always in your default
zone, so every worker can land in the same crowded pool and get reclaimed
together. EC2 Fleet with the "price-capacity-optimized" strategy ranks every
(type x zone) pool by spare capacity and price and launches into the best ones.

    python infra/launch_fleet.py extract 3             # launch 3 now
    python infra/launch_fleet.py extract 3 --keep      # ...and keep 3 alive until the stage is done
    python infra/launch_fleet.py safe 1 --keep
    python infra/launch_fleet.py experiments --keep    # one box running all experiments; relaunched
                                                       # after every spot reclaim until EXPERIMENTS_DONE
    python infra/launch_fleet.py experiments --keep --script remote_round2.sh --log round2.log --marker ROUND2

Workers are spread over different zones (one fleet call per worker, each
avoiding the zones already used), so one crowded pool can't reclaim them all.

--keep runs on your Mac (keep it awake: caffeinate -i python infra/launch_fleet.py ...).
Every 5 min it counts live workers and replaces reclaimed ones, but only while
there are unclaimed chunks left; it exits when every chunk of the stage is done.
Ctrl-C stops the watcher only - running workers carry on.

Needs the same env vars as launch_spot.sh: MOE_BUCKET, MOE_REPO,
MOE_INSTANCE_PROFILE. Uses the same bootstrap.sh, so the workers behave exactly
the same (lease chunks, upload results, terminate themselves).
All types below have 32 vCPU, so N workers = 32*N vCPU against your spot quota.
"""
import argparse
import base64
import os
import sys
import time
from collections import Counter
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

REGION = "us-east-1"
TYPES = ["c6a.8xlarge", "c7a.8xlarge", "c6i.8xlarge", "c7i.8xlarge", "c5a.8xlarge",
         "m6a.8xlarge", "m7a.8xlarge", "m6i.8xlarge", "m7i.8xlarge", "m5a.8xlarge"]
AMI_PARAM = "/aws/service/canonical/ubuntu/server/22.04/stable/current/amd64/hvm/ebs-gp2/ami-id"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "safe", "idle", "experiments"])
    ap.add_argument("count", type=int, nargs="?", default=1)
    ap.add_argument("--types", nargs="+", default=TYPES)
    ap.add_argument("--on-demand", action="store_true",
                    help="regular (non-spot) instances: never reclaimed, ~2x the price")
    ap.add_argument("--keep", action="store_true", help="watch and replace reclaimed workers until the stage is done")
    ap.add_argument("--script", default="remote_experiments.sh", help="experiments: script in infra/ to run")
    ap.add_argument("--log", default="experiments.log", help="experiments: log name under v2/results/")
    ap.add_argument("--marker", default="EXPERIMENTS", help="experiments: <MARKER>_DONE / <MARKER>_FAILED")
    ap.add_argument("--every", type=int, default=300, help="seconds between checks in --keep mode")
    args = ap.parse_args()
    try:
        bucket, repo = os.environ["MOE_BUCKET"], os.environ["MOE_REPO"]
    except KeyError as e:
        sys.exit(f"export {e.args[0]} first")
    profile = os.environ.get("MOE_INSTANCE_PROFILE", "moe-worker")

    ec2 = boto3.client("ec2", region_name=REGION)
    ami = boto3.client("ssm", region_name=REGION).get_parameter(Name=AMI_PARAM)["Parameter"]["Value"]
    ud = (Path(__file__).resolve().parent / "bootstrap.sh").read_text()
    boot_stage = "idle" if args.stage == "experiments" else args.stage   # experiments = idle box + SSM command
    ud = ud.replace("__BUCKET__", bucket).replace("__STAGE__", boot_stage).replace("__REPO__", repo)

    lt_name = f"moe-{args.stage}"
    data = {
        "ImageId": ami,
        "IamInstanceProfile": {"Name": profile},
        "InstanceInitiatedShutdownBehavior": "terminate",
        "BlockDeviceMappings": [{"DeviceName": "/dev/sda1",
                                 "Ebs": {"VolumeSize": 60, "VolumeType": "gp3", "DeleteOnTermination": True}}],
        "MetadataOptions": {"HttpTokens": "required", "HttpEndpoint": "enabled"},
        "UserData": base64.b64encode(ud.encode()).decode(),
        "TagSpecifications": [{"ResourceType": "instance",
                               "Tags": [{"Key": "Name", "Value": f"moe-{args.stage}"},
                                        {"Key": "project", "Value": "moe-paper"}]}],
    }
    try:
        r = ec2.create_launch_template(LaunchTemplateName=lt_name, LaunchTemplateData=data)
        version = r["LaunchTemplate"]["LatestVersionNumber"]
    except ClientError as e:
        if "AlreadyExists" not in e.response["Error"]["Code"]:
            raise
        r = ec2.create_launch_template_version(LaunchTemplateName=lt_name, LaunchTemplateData=data)
        version = r["LaunchTemplateVersion"]["VersionNumber"]

    subnets = ec2.describe_subnets(Filters=[{"Name": "default-for-az", "Values": ["true"]}])["Subnets"]
    if not subnets:
        sys.exit("no default subnets found in us-east-1 (default VPC missing?)")
    zone = {s["SubnetId"]: s["AvailabilityZone"] for s in subnets}
    lt = {"LaunchTemplateName": lt_name, "Version": str(version)}

    def launch(n, avoid_zones=()):
        """Launch n workers, one fleet call each, each in a zone not used yet."""
        used, got = set(avoid_zones), []
        for _ in range(n):
            subs = [s for s in subnets if s["AvailabilityZone"] not in used] or subnets
            overrides = [{"InstanceType": t, "SubnetId": s["SubnetId"]} for t in args.types for s in subs]
            try:
                market = ({"OnDemandOptions": {"AllocationStrategy": "lowest-price"}} if args.on_demand else
                          {"SpotOptions": {"AllocationStrategy": "price-capacity-optimized"}})
                r = ec2.create_fleet(
                    Type="instant",
                    LaunchTemplateConfigs=[{"LaunchTemplateSpecification": lt, "Overrides": overrides}],
                    TargetCapacitySpecification={"TotalTargetCapacity": 1, "DefaultTargetCapacityType":
                                                 "on-demand" if args.on_demand else "spot"},
                    **market,
                )
            except ClientError as e:
                print("create_fleet failed:", e.response["Error"]["Code"], e.response["Error"]["Message"][:150])
                break
            ok = False
            for grp in r.get("Instances", []):
                o = grp["LaunchTemplateAndOverrides"]["Overrides"]
                for iid in grp["InstanceIds"]:
                    z = zone.get(o.get("SubnetId"), "?")
                    print(f"launched {iid}  {o['InstanceType']:12s} {z}", flush=True)
                    used.add(z)
                    got.append(iid)
                    ok = True
            if not ok:
                errs = Counter(e.get("ErrorCode", "?") for e in r.get("Errors", []))
                print("no worker launched this round:", dict(errs), flush=True)
                if "VcpuLimitExceeded" in errs:
                    print("  (on-demand vCPU quota too low: Service Quotas > EC2 > 'Running On-Demand Standard instances')")
                if "MaxSpotInstanceCountExceeded" in errs:
                    print("  (spot quota full - reclaimed workers can count for ~10 min)")
                break
        return got

    ssm = boto3.client("ssm", region_name=REGION)
    exp_cmds = [
        "until grep -qE '^(idle: connect|BOOTSTRAP FAILED$)' /var/log/moe-bootstrap.log 2>/dev/null; do sleep 30; done",
        "if grep -q '^BOOTSTRAP FAILED$' /var/log/moe-bootstrap.log; then tail -40 /var/log/moe-bootstrap.log; exit 1; fi",
        "cd /opt/moe/repo && git pull -q",
        "systemd-run --unit=moe-exp bash -c 'bash /opt/moe/repo/pipeline_v2/infra/" + args.script +
        (f" {bucket} > /var/log/moe-exp.log 2>&1'" if args.script == "remote_experiments.sh" else
         f" {bucket} {args.log} > /var/log/moe-{args.log} 2>&1'"),
        "systemd-run --unit=moe-autoterm bash -c 'sleep 300; while systemctl is-active --quiet moe-exp; "
        "do sleep 60; done; sleep 120; shutdown -h now'",
    ]

    def start_experiments(iid, wait_s=1500):
        """Wait for the box to register with SSM, then send the experiment command."""
        t0 = time.time()
        while time.time() - t0 < wait_s:
            st = ec2.describe_instances(InstanceIds=[iid])["Reservations"][0]["Instances"][0]["State"]["Name"]
            if st not in ("pending", "running"):
                print(f"{iid} is {st} before it came online - will retry", flush=True)
                return False
            info = ssm.describe_instance_information(
                Filters=[{"Key": "InstanceIds", "Values": [iid]}])["InstanceInformationList"]
            if info and info[0]["PingStatus"] == "Online":
                cmd = ssm.send_command(InstanceIds=[iid], DocumentName="AWS-RunShellScript",
                                       Parameters={"commands": exp_cmds, "executionTimeout": ["3600"]})
                print(f"{iid} online - experiments command sent ({cmd['Command']['CommandId']})", flush=True)
                return True
            time.sleep(20)
        print(f"{iid} did not come online in {wait_s // 60} min", flush=True)
        return False

    if not args.keep:
        ids = launch(1 if args.stage == "experiments" else args.count)
        if args.stage == "experiments":
            for iid in ids:
                start_experiments(iid)
        print(f"{len(ids)}/{args.count} workers launched")
        return

    def live_workers():
        res = ec2.describe_instances(Filters=[
            {"Name": "tag:Name", "Values": [f"moe-{args.stage}"]},
            {"Name": "instance-state-name", "Values": ["pending", "running"]}])
        inst = [i for r in res["Reservations"] for i in r["Instances"]]
        return len(inst), {i["Placement"]["AvailabilityZone"] for i in inst}

    if args.stage == "experiments":
        # ---- watcher: keep one experiment box alive until the log says EXPERIMENTS_DONE
        s3 = boto3.client("s3", region_name=REGION)
        print("watching experiments: one box, relaunched after every reclaim (Ctrl-C stops watching only)", flush=True)
        last_zones = set()
        while True:
            try:
                log = s3.get_object(Bucket=bucket, Key=f"v2/results/{args.log}")["Body"].read().decode()
            except ClientError:
                log = ""
            n_done = sum(1 for ln in log.splitlines() if ln.startswith("done "))
            alive, zones = live_workers()
            last_zones = zones or last_zones
            print(f"{time.strftime('%H:%M')}  runs done (current box) {n_done}  boxes {alive}", flush=True)
            if f"{args.marker}_DONE" in log:
                print("experiments complete - the box terminates itself; watcher exits")
                return
            if f"{args.marker}_FAILED" in log:
                print("experiments FAILED - not relaunching. Last lines of the log:")
                print("\n".join(log.splitlines()[-15:]))
                return
            if alive == 0:
                # avoid the zone that was just reclaimed; AWS picks the safest pool among the rest
                for iid in launch(1, avoid_zones=last_zones):
                    start_experiments(iid)
            time.sleep(args.every)

    # ---- watcher: keep `count` workers alive while unclaimed chunks remain
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common import s3io                                     # noqa: E402
    from common.config import load_config                       # noqa: E402
    cfg = load_config()
    s3cfg = cfg["s3"]
    src = s3cfg["manifests_prefix"] + "chunks/" if args.stage == "extract" else s3cfg["features_prefix"]
    out = s3cfg["features_prefix"] if args.stage == "extract" else s3cfg["safe_prefix"]
    lease_dir = s3cfg["leases_prefix"] + ("A/" if args.stage == "extract" else "B/")

    def names(prefix):
        return {k.rsplit("/", 1)[-1] for k in s3io.list_keys(bucket, prefix, REGION) if k.endswith(".parquet")}

    print(f"watching stage {args.stage}: keep {args.count} workers until every chunk is done (Ctrl-C to stop watching)")
    while True:
        todo = names(src)
        done = names(out)
        leased = len(list(s3io.list_keys(bucket, lease_dir, REGION)))
        free = len(todo - done) - leased
        alive, zones = live_workers()
        print(f"{time.strftime('%H:%M')}  done {len(done & todo)}/{len(todo)}  leased {leased}  "
              f"workers {alive}", flush=True)
        if todo and not (todo - done):
            print(f"stage {args.stage} complete - workers terminate themselves; watcher exits")
            return
        need = min(args.count - alive, max(free, 0))
        if need > 0:
            launch(need, avoid_zones=zones)
        time.sleep(args.every)

if __name__ == "__main__":
    main()
