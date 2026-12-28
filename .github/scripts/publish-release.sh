#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail

tag=${RELEASE_TAG:?}
repo=${GITHUB_REPOSITORY:?}
sha=${GITHUB_SHA:?}
api="repos/$repo"
[[ $tag =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo 'Expected a tag like v1.0.0' >&2; exit 1; }

# A manual run may select main or the tag. Never create or move a Git ref here.
check_tag() {
    local type oid ref
    ref=$(gh api "$api/git/ref/tags/$tag")
    type=$(jq -r .object.type <<<"$ref")
    oid=$(jq -r .object.sha <<<"$ref")
    if [[ $type == tag ]]; then
        oid=$(gh api "$api/git/tags/$oid" --jq .object.sha)
    fi
    [[ $oid == "$sha" ]] || { echo "Tag $tag does not point to $sha" >&2; exit 1; }
}
check_tag
cd dist
files=(Anima-Muse.zip Dependency-sources.zip SHA256SUMS)
sha256sum Anima-Muse.zip Dependency-sources.zip | cmp - SHA256SUMS
prefix="run-${GITHUB_RUN_ID:?}-${GITHUB_RUN_ATTEMPT:?}"
declare -A digest previous incoming labels
for file in "${files[@]}"; do
    digest[$file]="sha256:$(sha256sum "$file" | cut -d' ' -f1)"
done

# Include drafts in the lookup. Preserve notes and draft status on an existing release.
lookup() {
    gh api --paginate "$api/releases?per_page=100" |
        jq -rs --arg tag "$tag" '.[][] | select(.tag_name == $tag) | .id'
}
id=$(lookup)
created=false
if [[ -z $id ]]; then
    gh release create "$tag" -R "$repo" --draft --verify-tag --target "$sha" \
        --title "Anima-Muse $tag" --notes "画像生成には[Anima-Muse.zip]($GITHUB_SERVER_URL/$repo/releases/download/$tag/Anima-Muse.zip)をお使いください。開発・検証の基準はAMD環境です。Intel環境でのbit一致は保証しません。"
    created=true
    id=$(lookup)
fi
[[ $id =~ ^[0-9]+$ ]]
release="$api/releases/$id"
original=$(gh api "$release")
jq -e --arg tag "$tag" '.tag_name == $tag and (.immutable != true)' <<<"$original" >/dev/null
for file in "${files[@]}"; do
    previous[$file]=$(jq -r --arg f "$file" '.assets[] | select(.name == $f) | .id' <<<"$original")
    labels[$file]=$(jq -r --arg f "$file" '.assets[] | select(.name == $f) | .label // ""' <<<"$original")
    if [[ $file == Dependency-sources.zip && -z ${labels[$file]} ]]; then
        labels[$file]='Dependency-sources.zip（開発者向け）'
    fi
done

asset="$api/releases/assets"
rename_asset() {
    gh api --silent -X PATCH "$asset/$1" -f name="$2" -f label="$3"
}
# Stage first so an upload failure leaves every existing download available.
committed=false
cleanup() {
    local status=$? file snapshot new old
    trap - EXIT
    if [[ $committed == false ]]; then
        set +e
        snapshot=$(gh api "$release") || exit 1
        for file in "${files[@]}"; do
            new=${incoming[$file]:-}
            if [[ -z $new ]]; then
                new=$(jq -r --arg f "$prefix-$file" '.assets[] | select(.name == $f) | .id' <<<"$snapshot")
            fi
            if [[ -n $new ]]; then gh api --silent -X DELETE "$asset/$new"; fi
            old=${previous[$file]}
            if [[ -n $old ]] && jq -e --arg id "$old" --arg f "$prefix-old-$file" \
                'any(.assets[]; (.id|tostring) == $id and .name == $f)' <<<"$snapshot" >/dev/null; then
                rename_asset "$old" "$file" "${labels[$file]}"
            fi
        done
    fi
    exit "$status"
}
trap cleanup EXIT
for file in "${files[@]}"; do mv "$file" "$prefix-$file"; done
gh release upload "$tag" -R "$repo" "$prefix-Anima-Muse.zip" "$prefix-Dependency-sources.zip" "$prefix-SHA256SUMS"
staged=$(gh api "$release")
for file in "${files[@]}"; do
    incoming[$file]=$(jq -er --arg name "$prefix-$file" --arg digest "${digest[$file]}" \
        '.assets[] | select(.name == $name and .state == "uploaded" and .digest == $digest) | .id' <<<"$staged")
done
check_tag
for file in "${files[@]}"; do
    if [[ -n ${previous[$file]} ]]; then
        rename_asset "${previous[$file]}" "$prefix-old-$file" ""
    fi
    rename_asset "${incoming[$file]}" "$file" "${labels[$file]}"
done
verified=$(gh api "$release")
for file in "${files[@]}"; do
    jq -e --arg name "$file" --arg digest "${digest[$file]}" --arg id "${incoming[$file]}" \
        'any(.assets[]; .name == $name and (.id|tostring) == $id and .digest == $digest)' <<<"$verified" >/dev/null
done
check_tag
args=(-f "target_commitish=$sha")
if [[ $created == true ]]; then args+=(-F draft=false); fi
gh api -X PATCH "$release" "${args[@]}" --jq .html_url
committed=true
for file in "${files[@]}"; do
    if [[ -n ${previous[$file]} ]]; then
        gh api --silent -X DELETE "$asset/${previous[$file]}"
    fi
done
