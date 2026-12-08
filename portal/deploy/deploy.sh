#!/usr/bin/env bash
# Deploy the crown portal to AWS (https://crownphenology.org). Every step can
# be run again; each one only changes what differs.
#
#   portal/deploy/deploy.sh secrets   # once: the three secrets, in SSM Parameter Store
#   portal/deploy/deploy.sh cert      # once: request the certificate; prints the DNS
#                                     #   records to add at Cloudflare, then waits
#   portal/deploy/deploy.sh stack     # build the function and create/update everything
#   portal/deploy/deploy.sh site      # upload the pages (portal/static)
#   portal/deploy/deploy.sh data      # upload imagery, results and labeling files
#   portal/deploy/deploy.sh seed      # queue tasks (and the first admin: ADMIN_EMAIL=...)
#   portal/deploy/deploy.sh invite    # create the first admin's sign-in (ADMIN_EMAIL=...)
#   portal/deploy/deploy.sh code      # shortcut: stack + site after a code change
#
# Uses the default AWS CLI profile. DNS for the domain is at Cloudflare and is
# not managed here: after `stack`, point crownphenology.org and www at the
# printed CloudFront name (CNAME, proxy off).
set -euo pipefail

REGION=us-east-1
DOMAIN=crownphenology.org
STACK=crownphenology
SSM_PREFIX=/crownphenology
DATA_DIR=${DATA_DIR:-/Volumes/Earth03/flower/portal}

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BUILD=$HERE/build
PY=${PY:-$ROOT/portal/.venv/bin/python}
export AWS_DEFAULT_REGION=$REGION AWS_PAGER=""

ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
BUCKET=crownphenology-$ACCOUNT
CODE_BUCKET=crownphenology-deploy-$ACCOUNT

say() { printf '\n== %s\n' "$*"; }
output() { aws cloudformation describe-stacks --stack-name "$STACK" \
             --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text; }
has_param() { aws ssm get-parameter --name "$1" >/dev/null 2>&1; }
# Secret values go to the CLI through a file, never the command line or the screen.
put_secret() {   # name, file holding the value
  aws ssm put-parameter --name "$1" --type SecureString --value "file://$2" >/dev/null
  echo "created $1"
}

secrets() {
  say "Secrets in SSM Parameter Store ($SSM_PREFIX/)"
  local tmp; tmp=$(mktemp -d); trap 'rm -rf "$tmp"' RETURN
  umask 077
  for name in session-secret origin-secret; do
    if has_param "$SSM_PREFIX/$name"; then echo "kept $SSM_PREFIX/$name"; continue; fi
    openssl rand -hex 32 | tr -d '\n' > "$tmp/$name"
    put_secret "$SSM_PREFIX/$name" "$tmp/$name"
  done
  # The key the function signs CloudFront cookies with. Its public half is in
  # the open (a String parameter) so `stack` can hand it to CloudFront.
  if has_param "$SSM_PREFIX/cf-private-key"; then echo "kept $SSM_PREFIX/cf-private-key"; else
    openssl genrsa -traditional -out "$tmp/key.pem" 2048 2>/dev/null
    openssl rsa -in "$tmp/key.pem" -pubout -out "$tmp/pub.pem" 2>/dev/null
    put_secret "$SSM_PREFIX/cf-private-key" "$tmp/key.pem"
    aws ssm put-parameter --name "$SSM_PREFIX/cf-public-key" --type String --overwrite \
      --value "file://$tmp/pub.pem" >/dev/null
    echo "created $SSM_PREFIX/cf-public-key"
  fi
}

cert_arn() {
  aws acm list-certificates --includes keyTypes=RSA_2048,EC_prime256v1 \
    --query "CertificateSummaryList[?DomainName=='$DOMAIN'].CertificateArn | [0]" --output text
}

cert() {
  say "Certificate for $DOMAIN and www.$DOMAIN"
  local arn; arn=$(cert_arn)
  if [ "$arn" = None ] || [ -z "$arn" ]; then
    arn=$(aws acm request-certificate --domain-name "$DOMAIN" \
            --subject-alternative-names "www.$DOMAIN" --validation-method DNS \
            --query CertificateArn --output text)
    echo "requested $arn"; sleep 8
  fi
  echo "Add these CNAME records at Cloudflare (proxy off) if they are not there yet:"
  aws acm describe-certificate --certificate-arn "$arn" --output text \
    --query 'Certificate.DomainValidationOptions[].ResourceRecord.[Name,Value]'
  echo "status: $(aws acm describe-certificate --certificate-arn "$arn" \
                    --query Certificate.Status --output text)"
  if [ "${1:-}" = wait ]; then
    aws acm wait certificate-validated --certificate-arn "$arn"; echo issued
  fi
}

build() {
  say "Building the function package"
  rm -rf "$BUILD/pkg"; mkdir -p "$BUILD/pkg/portal"
  # boto3 comes with the Lambda runtime. Wheels for Lambda's Linux/arm64.
  "$PY" -m pip install --quiet --target "$BUILD/pkg" --platform manylinux2014_aarch64 \
    --implementation cp --python-version 3.12 --only-binary=:all: --upgrade \
    -r "$HERE/requirements.txt"
  cp "$ROOT/portal/__init__.py" "$BUILD/pkg/portal/"
  mkdir -p "$BUILD/pkg/portal/app"
  cp "$ROOT"/portal/app/*.py "$BUILD/pkg/portal/app/"
  find "$BUILD/pkg" -name __pycache__ -prune -exec rm -rf {} +
  # Fixed timestamps, so an unchanged package has an unchanged hash.
  find "$BUILD/pkg" -exec touch -t 202001010000 {} +
  rm -f "$BUILD/function.zip"
  (cd "$BUILD/pkg" && find . -type f | LC_ALL=C sort | zip -X -q "$BUILD/function.zip" -@)
  echo "$(du -h "$BUILD/function.zip" | cut -f1) $BUILD/function.zip"
}

stack() {
  build
  say "Stack $STACK"
  aws s3api head-bucket --bucket "$CODE_BUCKET" 2>/dev/null || {
    aws s3api create-bucket --bucket "$CODE_BUCKET" >/dev/null
    aws s3api put-public-access-block --bucket "$CODE_BUCKET" --public-access-block-configuration \
      BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
    echo "created s3://$CODE_BUCKET"
  }
  local key arn tmp
  key=function/$(shasum -a 256 "$BUILD/function.zip" | cut -c1-16).zip
  aws s3api head-object --bucket "$CODE_BUCKET" --key "$key" >/dev/null 2>&1 \
    || aws s3 cp --only-show-errors "$BUILD/function.zip" "s3://$CODE_BUCKET/$key"
  arn=$(cert_arn)
  [ "$(aws acm describe-certificate --certificate-arn "$arn" --query Certificate.Status --output text)" = ISSUED ] \
    || { echo "The certificate is not issued yet: run '$0 cert wait'." >&2; exit 1; }
  # Parameters through a file, so the origin secret is not on a command line.
  tmp=$(mktemp); trap 'rm -f "$tmp"' RETURN; chmod 600 "$tmp"
  "$PY" - "$tmp" "$DOMAIN" "$arn" "$CODE_BUCKET" "$key" "$SSM_PREFIX" <<'EOF'
import json, sys, boto3
out, domain, arn, bucket, key, prefix = sys.argv[1:]
ssm = boto3.client('ssm')
get = lambda n: ssm.get_parameter(Name=f'{prefix}/{n}', WithDecryption=True)['Parameter']['Value']
json.dump([f'DomainName={domain}', f'CertificateArn={arn}', f'CodeBucket={bucket}',
           f'CodeKey={key}', f'SsmPrefix={prefix}',
           f'CookiePublicKey={get("cf-public-key")}', f'OriginSecret={get("origin-secret")}'],
          open(out, 'w'))
EOF
  aws cloudformation deploy --stack-name "$STACK" --template-file "$HERE/template.yaml" \
    --capabilities CAPABILITY_NAMED_IAM --no-fail-on-empty-changeset \
    --parameter-overrides "file://$tmp"
  echo "CloudFront: $(output DistributionDomain)  (point $DOMAIN and www.$DOMAIN at it)"
}

site() {
  say "Pages -> s3://$BUCKET/site/"
  # Revalidated on every load, so a deploy shows up at once.
  aws s3 sync "$ROOT/portal/static/" "s3://$BUCKET/site/" --delete --only-show-errors \
    --exclude '.DS_Store' --exclude '*/.DS_Store' --cache-control 'no-cache'
  echo done
}

data() {
  say "Data -> s3://$BUCKET/ (from $DATA_DIR)"
  [ -d "$DATA_DIR/cogs" ] || { echo "$DATA_DIR is not there (is the drive mounted?)" >&2; exit 1; }
  local quiet=(--only-show-errors --exclude '.DS_Store' --exclude '*/.DS_Store' --exclude '*.log')
  # Compared by size, not time: a rebuilt file of the same size would be
  # missed, so rebuilds that keep sizes need `aws s3 cp` for those files.
  aws s3 sync "$DATA_DIR/labeling-data/" "s3://$BUCKET/labeling-data/" --delete "${quiet[@]}"
  aws s3 sync "$DATA_DIR/results/" "s3://$BUCKET/results-data/" --delete "${quiet[@]}" \
    --exclude '*/data.json' --cache-control 'no-cache'
  # A result set's data file is past the 10 MB up to which CloudFront will
  # compress, so it is stored compressed (17.5 MB becomes about 3).
  local f run gz; gz=$(mktemp)
  for f in "$DATA_DIR"/results/*/data.json; do
    run=$(basename "$(dirname "$f")")
    gzip -9 -c "$f" > "$gz"
    aws s3 cp --only-show-errors "$gz" "s3://$BUCKET/results-data/$run/data.json" \
      --content-encoding gzip --content-type application/json --cache-control 'no-cache'
  done
  rm -f "$gz"
  aws s3 sync "$DATA_DIR/planet/" "s3://$BUCKET/planet/" --delete "${quiet[@]}" \
    --exclude '*.json' --cache-control 'private, max-age=3600'
  aws s3 sync "$DATA_DIR/cogs/" "s3://$BUCKET/cogs/" --size-only "${quiet[@]}" \
    --content-type image/tiff --cache-control 'private, max-age=604800'
  echo done
}

seed() {
  say "Queue tasks -> DynamoDB table $(output TableName)"
  "$PY" "$ROOT/portal/app/export.py" seed --table "$(output TableName)" --region "$REGION" \
    ${ADMIN_EMAIL:+--admin "$ADMIN_EMAIL"} ${MIGRATE:+--migrate}
}

invite() {
  : "${ADMIN_EMAIL:?set ADMIN_EMAIL}"
  say "Sign-in for the first admin"
  aws cognito-idp admin-create-user --user-pool-id "$(output UserPoolId)" \
    --username "$ADMIN_EMAIL" --desired-delivery-mediums EMAIL \
    --user-attributes Name=email,Value="$ADMIN_EMAIL" Name=email_verified,Value=true \
    --query User.UserStatus --output text
}

case "${1:-}" in
  secrets|site|data|seed|invite|stack|build) "$1" ;;
  cert) cert "${2:-}" ;;
  code) stack; site ;;
  *) sed -n '2,17p' "$0"; exit 1 ;;
esac
