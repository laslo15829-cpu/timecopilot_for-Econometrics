"""Starts the Space. The optional models run in spawned processes, which import
this file again: everything is under the guard, so that they load neither the
server nor ZeroGPU."""

if __name__ == "__main__":
    import server

    server.demo.queue(max_size=10).launch(ssr_mode=False)
