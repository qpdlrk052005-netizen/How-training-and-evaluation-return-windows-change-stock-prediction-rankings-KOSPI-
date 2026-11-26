#!/usr/bin/env bash
# Launch the AWS share of the v2 development run (Mamba) with NO key pair and NO SSH.
# Run in AWS CloudShell, in the same region as the S3 bucket that holds KOSPI_v2_aws.zip:
#   aws s3 cp s3://<bucket>/launch_cloudshell.sh . && bash launch_cloudshell.sh <bucket>
# The GPU instance downloads the zip, trains with a hard stop (run_aws.sh, 95 min), uploads results/ and logs/ to the
# bucket and terminates itself. A safety shutdown after 112 minutes terminates it in any case (2-hour budget).
set -euo pipefail
BUCKET="${1:?usage: bash launch_cloudshell.sh <bucket-name> [instance-type]}"
TYPE="${2:-}"
DEADLINE_MIN="${DEADLINE_MIN:-95}"
NAME=kospi-v2
ROLE=kospi-v2-ec2
REGION="${AWS_REGION:-$(aws configure get region || true)}"
echo "== region ${REGION:-?}, bucket $BUCKET"
aws s3api head-object --bucket "$BUCKET" --key KOSPI_v2_aws.zip >/dev/null \
  || { echo "KOSPI_v2_aws.zip is not in s3://$BUCKET (upload it first, same region)"; exit 1; }

# 1) GPU quota: vCPUs for on-demand G instances (g5.48xlarge = 192, g5.12xlarge = 48)
Q=$(aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA \
      --query 'Quota.Value' --output text 2>/dev/null || echo "?")
echo "== on-demand G/VT vCPU quota: $Q"
if [ -z "$TYPE" ]; then
  if [ "$Q" = "?" ] || awk "BEGIN{exit !($Q >= 192)}"; then TYPE=g5.48xlarge
  elif awk "BEGIN{exit !($Q >= 48)}"; then TYPE=g5.12xlarge
  else
    echo "Quota $Q vCPU is too small (need 48, best 192)."
    echo "Service Quotas > Amazon EC2 > 'Running On-Demand G and VT instances' > Request increase (192)."
    exit 1
  fi
fi
echo "== instance type $TYPE"

# 2) IAM role: the instance may read and write this bucket only
if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
fi
aws iam put-role-policy --role-name "$ROLE" --policy-name "s3-$NAME" --policy-document \
  "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:PutObject\",\"s3:ListBucket\"],\"Resource\":[\"arn:aws:s3:::$BUCKET\",\"arn:aws:s3:::$BUCKET/*\"]}]}"
if ! aws iam get-instance-profile --instance-profile-name "$ROLE" >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name "$ROLE" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$ROLE" --role-name "$ROLE"
fi

# 3) latest Deep Learning AMI (GPU PyTorch, Ubuntu 22.04, x86_64)
FILTERS=("Name=name,Values=Deep Learning OSS Nvidia Driver AMI GPU PyTorch*Ubuntu 22.04*"
         "Name=state,Values=available" "Name=architecture,Values=x86_64")
AMI=$(aws ec2 describe-images --owners amazon --filters "${FILTERS[@]}" \
        --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
ROOTDEV=$(aws ec2 describe-images --image-ids "$AMI" --query 'Images[0].RootDeviceName' --output text)
echo "== AMI $AMI ($(aws ec2 describe-images --image-ids "$AMI" --query 'Images[0].Name' --output text))"
[ "$AMI" != "None" ] || { echo "no Deep Learning AMI found in this region"; exit 1; }

# 4) boot script: download, train, upload, terminate
UD=$(mktemp)
cat > "$UD" <<'EOF'
#!/bin/bash
exec > /var/log/kospi_v2.log 2>&1
set -x
shutdown -h +112                       # safety net: with shutdown behaviour "terminate" the instance deletes itself
BUCKET=__BUCKET__
export HOME=/home/ubuntu PYTHONIOENCODING=utf-8
cd /home/ubuntu
if [ -f /opt/pytorch/bin/activate ]; then source /opt/pytorch/bin/activate; fi
command -v aws >/dev/null || python3 -m pip install --quiet awscli
push() {
  aws s3 cp /var/log/kospi_v2.log "s3://$BUCKET/logs/kospi_v2.log" --only-show-errors
  [ -f run_aws.log ] && aws s3 cp run_aws.log "s3://$BUCKET/logs/run_aws.log" --only-show-errors
  return 0
}
( while true; do sleep 120; push; done ) &
finish() {
  [ -f results_aws.tar.gz ] && aws s3 cp results_aws.tar.gz "s3://$BUCKET/results/results_aws.tar.gz" --only-show-errors
  push
  shutdown -h now
}
trap finish EXIT
aws s3 cp "s3://$BUCKET/KOSPI_v2_aws.zip" . --only-show-errors
python3 -m zipfile -e KOSPI_v2_aws.zip .
chown -R ubuntu:ubuntu /home/ubuntu
bash KOSPI_v2/rev4/aws/setup.sh
DEADLINE_MIN=__DEADLINE__ bash KOSPI_v2/rev4/aws/run_aws.sh
EOF
sed -i "s/__BUCKET__/$BUCKET/; s/__DEADLINE__/$DEADLINE_MIN/" "$UD"

# 5) launch (no key pair, no inbound ports); try each default subnet if one zone has no capacity
SUBNETS=$(aws ec2 describe-subnets --filters Name=default-for-az,Values=true --query 'Subnets[].SubnetId' --output text)
[ -n "$SUBNETS" ] || { echo "no default VPC subnets in this region"; exit 1; }
IID=""
for attempt in 1 2 3 4 5 6; do                   # a new instance profile needs a few seconds to become usable
  for SN in $SUBNETS; do
    if IID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --subnet-id "$SN" \
        --iam-instance-profile "Name=$ROLE" --instance-initiated-shutdown-behavior terminate \
        --block-device-mappings "[{\"DeviceName\":\"$ROOTDEV\",\"Ebs\":{\"VolumeSize\":100,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]" \
        --user-data "file://$UD" --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" \
        --query 'Instances[0].InstanceId' --output text 2>/tmp/kospi_err); then
      break 2
    fi
    IID=""
    echo "   subnet $SN: $(tail -1 /tmp/kospi_err)"
    grep -q "Invalid IAM Instance Profile" /tmp/kospi_err && break
    grep -q "VcpuLimitExceeded\|PendingVerification" /tmp/kospi_err && { echo "quota/verification problem: stop"; exit 1; }
  done
  echo "   retrying in 10 s"; sleep 10
done
[ -n "$IID" ] || { echo "could not launch"; exit 1; }
echo
echo "== launched $IID ($TYPE). It will finish and delete itself within about 115 minutes."
echo "   progress : aws s3 cp s3://$BUCKET/logs/run_aws.log - | tail -20"
echo "   boot log : aws s3 cp s3://$BUCKET/logs/kospi_v2.log - | tail -20"
echo "   state    : aws ec2 describe-instances --instance-ids $IID --query 'Reservations[0].Instances[0].State.Name' --output text"
echo "   results  : s3://$BUCKET/results/results_aws.tar.gz  (S3 console > bucket > results > Download)"
echo "   stop now : aws ec2 terminate-instances --instance-ids $IID"
