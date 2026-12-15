# AWS S3 — AccessDenied on an object read

## Reproduce a 403 with the actual workload identity

A reporting job can list a general purpose bucket but receives `An error occurred (AccessDenied) when calling the GetObject operation: Access Denied`. Run diagnostics in the same role, region and network path as the failure. Replace the example bucket and exact case-sensitive key. Use an approved non-sensitive test object for the read.

```bash
BUCKET=example-reports
KEY=exports/daily.csv
REGION=ap-south-1
aws sts get-caller-identity --query '{Account:Account,Arn:Arn}'
aws s3api head-object --bucket "$BUCKET" --key "$KEY" --region "$REGION" --query '{Encryption:ServerSideEncryption,Length:ContentLength}'
aws s3api get-object --bucket "$BUCKET" --key "$KEY" --region "$REGION" --range bytes=0-0 /dev/null
```

The final command reads one byte of a nonempty object on Unix. HEAD may return a generic 403. A missing key can also return 403 when the caller lacks s3:ListBucket. Verify spelling and existence with the owner before requesting permissions.

## ListBucket succeeds but GetObject fails

Listing uses `s3:ListBucket` on `arn:aws:s3:::example-reports`. Reading the current object requires `s3:GetObject` on an object ARN such as `arn:aws:s3:::example-reports/exports/daily.csv`. A bucket ARN alone does not cover object reads. A request for a specific version requires `s3:GetObjectVersion`. Match the failing API operation to the narrowest required action and resource.

## Explicit deny versus missing allow

If the denial mentions an explicit deny, another Allow cannot override it. Review applicable identity and bucket policies, organization controls, permissions boundaries, session restrictions and VPC endpoint policies with their owners. For a job that fails only outside a VPC, check bucket conditions such as aws:SourceVpce. Restore the intended request path. For cross-account reads verify permissions on both sides. Keep Block Public Access enabled.

## HEAD succeeds but SSE-KMS download fails

Ordinary metadata access can succeed while downloading an SSE-KMS object fails. If encryption shows aws:kms, verify effective kms:Decrypt access to the actual key through the key policy and applicable IAM permissions or grants. Compare a working object under the same prefix for a different key. Request only the necessary access through the key owner.

## Verify the original operation

Retry the same read as the workload and run the reporting job. Confirm the intended object succeeds and unrelated prefixes remain restricted. If unresolved, record UTC time, request ID, operation and sanitized principal and resource identifiers. Exclude credentials and signed URLs.

## Official reference

[Operator guide](https://docs.aws.amazon.com/AmazonS3/latest/userguide/troubleshoot-403-errors.html)
