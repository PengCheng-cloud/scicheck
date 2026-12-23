# Put SciCheck on AWS

One Lambda function runs the same container image that is tested in CI. You pay only while a check runs.

**Why Lambda?** A demo is used a few times a day. A server that runs all day (ECS, EC2) would cost money while nobody uses it. The price is a slow first request after a pause (a "cold start"), because Lambda then has to start the container and load the model. Everything comes from this one function, so the page itself also waits for it.

## What you need
- your own AWS account and the tools `aws`, `sam` and `docker`
- your own prepaid key for the language model with a small balance (this is the hard cost limit)

## Steps (region: Frankfurt)
```bash
export AWS_REGION=eu-central-1
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
ECR=$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com

# 1. Copy the published image into your own registry. Lambda only reads images from ECR in the same region.
#    CI publishes the image 2.0.0 when the tag v2.0.0 is pushed.
aws ecr create-repository --repository-name scicheck
aws ecr get-login-password | docker login --username AWS --password-stdin $ECR
docker pull --platform linux/amd64 ghcr.io/pengcheng-cloud/scicheck:2.0.0
docker tag ghcr.io/pengcheng-cloud/scicheck:2.0.0 $ECR/scicheck:2.0.0
docker push $ECR/scicheck:2.0.0

# 2. Create everything in template.yaml. SAM asks for the key (it is hidden) and your mail address.
#    SAM does not read AWS_REGION, so the region is written out.
sam deploy --guided --region eu-central-1 --template-file infra/template.yaml --stack-name scicheck --capabilities CAPABILITY_IAM \
  --parameter-overrides ImageUri=$ECR/scicheck:2.0.0
```
SAM prints the public address (`Url`) and the name of the function (`FunctionName`) at the end.

## Check it
```bash
URL=<the printed address>
time curl -s ${URL%/}/health        # first call = cold start
time curl -s ${URL%/}/health        # second call = warm
```

## Limit the number of parallel copies
Parallel requests start more copies of the function. Look at your limit with `aws lambda get-account-settings`. New accounts are often capped at 10. That limits the damage but not to zero: 10 busy copies with 2 GB for a whole month would cost several hundred USD, so read the cost mail. AWS always keeps 100 copies unreserved, so from a limit of 105 on you can allow at most 5 for SciCheck:
```bash
aws lambda put-function-concurrency --function-name <FunctionName printed by sam> --reserved-concurrent-executions 5
```

## Limits that are only soft here
Every running copy of the function counts its own requests and model calls, because the counters live in memory. With more traffic the counters would move to a shared store such as DynamoDB. Until then the prepaid balance of the model key is the real limit, and the template sends a mail when the monthly AWS cost passes 5 USD.

## Remove everything
```bash
sam delete --stack-name scicheck --region eu-central-1
aws ecr delete-repository --repository-name scicheck --region eu-central-1 --force
```
