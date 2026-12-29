function escapeHtmlAttr(value: string): string {
	return value
		.replace(/&/g, '&amp;')
		.replace(/"/g, '&quot;')
		.replace(/'/g, '&#39;')
		.replace(/</g, '&lt;')
		.replace(/>/g, '&gt;');
}

function sanitizeHttpUrl(src: string): string | null {
	try {
		const parsed = new URL(src.trim());

		return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? parsed.href : null;
	} catch {
		return null;
	}
}

/**
 * Simplified HTML fallback for external images that fail to load.
 * Displays a centered message with a link to open the image in a new tab.
 */
export function getImageErrorFallbackHtml(src: string): string {
	const safe = sanitizeHttpUrl(src);
	const linkHtml = safe
		? `<a href="${escapeHtmlAttr(safe)}" target="_blank" rel="noopener noreferrer">(open link)</a>`
		: '';

	return `<div class="image-error-content">
		<span>Image cannot be displayed</span>
		${linkHtml}
	</div>`;
}
