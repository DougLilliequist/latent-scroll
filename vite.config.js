import { defineConfig } from 'vite';
import { fileURLToPath, URL } from 'node:url';

const dgpu = (p) => fileURLToPath(new URL(`./lib/dgpu/${p}`, import.meta.url));

export default defineConfig({
	// relative, so a build works from any path (e.g. a GitHub Pages project site)
	base: './',
	resolve: {
		// dgpu's own source imports via these aliases: keep in sync with the submodule
		alias: {
			dgpu: dgpu('src/index.js'),
			'@core': dgpu('src/core'),
			'@math': dgpu('src/math'),
			'@modules': dgpu('src/modules'),
			'@vfx': dgpu('src/vfx'),
			'@utils': dgpu('src/utils'),
		},
	},
	server: {
		port: 5175,
		strictPort: false,
		hmr: false,
	},
});
