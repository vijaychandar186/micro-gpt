(function () {
  const body = document.body;
  const DATA_URL = body.dataset.lossUrl || "loss.data.json";
  const POLL_MS = Number(body.dataset.pollMs || "1000");

  angular
    .module("lossApp", [])
    .controller("LossCtrl", ["$http", "$interval", "$timeout", function ($http, $interval, $timeout) {
      const vm = this;
      vm.pollMs = POLL_MS;
      vm.step = 0;
      vm.latestLossText = "-";
      vm.losses = [];

      const canvas = document.getElementById("lossChart");
      const ctx = canvas.getContext("2d");
      const w = canvas.width;
      const h = canvas.height;
      const pad = { left: 56, right: 20, top: 18, bottom: 40 };
      const pw = w - pad.left - pad.right;
      const ph = h - pad.top - pad.bottom;

      function draw() {
        ctx.clearRect(0, 0, w, h);
        ctx.strokeStyle = "#d8dfdf";
        ctx.lineWidth = 1;
        for (let i = 0; i <= 5; i++) {
          const y = pad.top + (ph * i / 5);
          ctx.beginPath();
          ctx.moveTo(pad.left, y);
          ctx.lineTo(w - pad.right, y);
          ctx.stroke();
        }

        if (vm.losses.length === 0) return;

        let min = Math.min(...vm.losses);
        let max = Math.max(...vm.losses);
        if (Math.abs(max - min) < 1e-12) max = min + 1e-6;
        const n = vm.losses.length;

        function sx(i) {
          return pad.left + (n === 1 ? 0 : (i / (n - 1)) * pw);
        }

        function sy(v) {
          return pad.top + ((max - v) / (max - min)) * ph;
        }

        ctx.strokeStyle = "#0f766e";
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const x = sx(i);
          const y = sy(vm.losses[i]);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();

        ctx.fillStyle = "#5d6c73";
        ctx.font = "12px sans-serif";
        ctx.fillText(`min ${min.toFixed(4)}`, pad.left, h - 12);
        ctx.fillText(`max ${max.toFixed(4)}`, pad.left + 140, h - 12);
        ctx.fillText(`points ${n}`, pad.left + 280, h - 12);
      }

      function tick() {
        $http.get(DATA_URL, { params: { t: Date.now() }, cache: false }).then(function (resp) {
          let data = resp.data || {};
          if (typeof data === "string") {
            try {
              data = JSON.parse(data);
            } catch (_err) {
              data = {};
            }
          }
          vm.losses = Array.isArray(data.losses) ? data.losses : [];
          vm.step = typeof data.step === "number" ? data.step : vm.losses.length;
          if (typeof data.latest_loss === "number") {
            vm.latestLossText = data.latest_loss.toFixed(4);
          } else {
            vm.latestLossText = "-";
          }
          draw();
        }, function () {
          // Keep polling even if one request fails.
        });
      }

      $timeout(tick, 0);
      $interval(tick, POLL_MS);
    }]);

  angular.element(document).ready(function () {
    angular.bootstrap(document.body, ["lossApp"]);
  });
})();
