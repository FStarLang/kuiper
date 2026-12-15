#!/bin/bash

set -eux

for p in FStar; do
	pushd $p
	if ! git remote | grep -q upstream; then
		echo "Adding upstream remote"
		git remote add upstream https://github.com/FStarLang/$p
	fi

	# Not master's head, but the newest commit F* published a nightly binary
	# package of: that is what the build downloads (scripts/get-fstar-nightly.sh).
	tag=$(git ls-remote --tags https://github.com/FStarLang/FStar-nightly 'nightly-*' \
		| awk '{ sub("refs/tags/", "", $2); print $2 }' \
		| grep -E '^nightly-[0-9]{4}-[0-9]{2}-[0-9]{2}$' | sort | tail -n1)
	target=$(git ls-remote https://github.com/FStarLang/FStar-nightly "refs/tags/$tag" | cut -f1)

	echo "$ git fetch upstream $target  # $tag"
	git fetch upstream "$target"

	echo "$ git rebase $target"
	git rebase "$target"

	popd
done
