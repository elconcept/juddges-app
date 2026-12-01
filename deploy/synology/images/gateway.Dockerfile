FROM nginx:stable-bookworm@sha256:552e7481ca93ffccd046aa658dbbed22caefbc09c66fa7cd247cbb90b8a5c609
COPY deploy/synology/nginx.conf /etc/nginx/nginx.conf
RUN nginx -t
