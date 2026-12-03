FROM ubuntu:26.04

ENV DEBIAN_FRONTEND=noninteractive

# pdflatex and packages: plotting (rsmf, docs/template.tex)
RUN apt-get update && apt-get install -y \
        apt-utils \
	vim \
	git \
        python3.14 \
        python3-pip \
        texlive-latex-recommended \
        texlive-latex-extra \
        texlive-fonts-recommended \
        texlive-publishers \
        cm-super

# python packages
WORKDIR /root/install
RUN ln -s /usr/bin/python3 /usr/bin/python

RUN pip install --break-system-packages --ignore-installed --upgrade pip

COPY ./docker/requirements.txt /root/install/
RUN pip install --break-system-packages --requirement /root/install/requirements.txt

WORKDIR /root/sun_ilqr
