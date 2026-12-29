/**
 * Rehype plugin to enhance links with security attributes.
 *
 * Adds target="_blank" and rel="noopener noreferrer" to all anchor elements,
 * ensuring external links open in new tabs safely.
 */

import type { Element, Root } from 'hast';
import type { Plugin } from 'unified';
import { visit } from 'unist-util-visit';

/**
 * Rehype plugin that adds security attributes to all links.
 * This plugin ensures external links open in new tabs safely by adding:
 * - target="_blank"
 * - rel="noopener noreferrer"
 */
function isSafeLinkHref(rawHref: unknown): boolean {
	if (typeof rawHref !== 'string') return false;

	const trimmed = rawHref.trim();

	if (!trimmed) return false;

	// Relative links / fragments
	if (/^(?:#|\/|\.\/|\.\.\/)/.test(trimmed)) return true;

	// Strip ASCII control characters and whitespace before scheme check (browser normalization defense)
	const cleaned = trimmed.replace(/[\u0000-\u0020\u007f]+/g, '');

	if (!cleaned) return false;

	const colon = cleaned.indexOf(':');
	const slash = cleaned.indexOf('/');
	const query = cleaned.indexOf('?');
	const hash = cleaned.indexOf('#');
	const firstDelim = [slash, query, hash].filter((i) => i >= 0).sort((a, b) => a - b)[0] ?? -1;

	// No scheme delimiter before path/query/hash => relative URL
	if (colon === -1 || (firstDelim !== -1 && colon > firstDelim)) return true;

	const scheme = cleaned.slice(0, colon + 1).toLowerCase();

	return scheme === 'http:' || scheme === 'https:' || scheme === 'mailto:' || scheme === 'file:';
}

function isSafeImageSrc(rawSrc: unknown): boolean {
	if (typeof rawSrc !== 'string') return false;

	const trimmed = rawSrc.trim();

	if (!trimmed) return false;

	if (/^(?:\/|\.\/|\.\.\/)/.test(trimmed)) return true;

	const cleaned = trimmed.replace(/[\u0000-\u0020\u007f]+/g, '');
	const colon = cleaned.indexOf(':');
	const slash = cleaned.indexOf('/');
	const query = cleaned.indexOf('?');
	const hash = cleaned.indexOf('#');
	const firstDelim = [slash, query, hash].filter((i) => i >= 0).sort((a, b) => a - b)[0] ?? -1;

	if (colon === -1 || (firstDelim !== -1 && colon > firstDelim)) return true;

	const scheme = cleaned.slice(0, colon + 1).toLowerCase();

	if (scheme === 'http:' || scheme === 'https:') return true;

	if (scheme === 'data:') {
		return /^data:image\/(?:png|jpe?g|gif|webp|avif|bmp|x-icon);/i.test(cleaned);
	}

	return false;
}

export const rehypeEnhanceLinks: Plugin<[], Root> = () => {
	return (tree: Root) => {
		visit(tree, 'element', (node: Element) => {
			if (node.tagName === 'img') {
				const props = node.properties ?? {};

				if (props.src && !isSafeImageSrc(props.src)) {
					delete props.src;
					node.properties = props;
				}
				return;
			}

			if (node.tagName !== 'a') return;

			const props = node.properties ?? {};

			// Only modify if href exists
			if (!props.href) return;

			if (!isSafeLinkHref(props.href)) {
				delete props.href;
				node.properties = props;
				return;
			}

			props.target = '_blank';
			props.rel = ['noopener', 'noreferrer'];
			node.properties = props;
		});
	};
};
