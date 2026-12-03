#!/bin/bash

docker run --rm -it \
	--user "$(id -u):$(id -g)" \
	--env="HOME=/tmp" \
	--env="MPLCONFIGDIR=/tmp/mpl" \
	--env="USER=user" \
	--hostname=sun_ilqr \
	--env='PS1=$USER@\h:\w\$ ' \
	--volume="$PWD:/work/sun_ilqr" \
	--workdir=/work/sun_ilqr \
	sun_ilqr:latest bash --norc
