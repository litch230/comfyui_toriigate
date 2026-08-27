import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "ComfyUI.ToriiGate.GroundingBuilder",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name === "ToriiGate_GroundingBuilder") {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                if (onNodeCreated) {
                    onNodeCreated.apply(this, arguments);
                }

                const node = this;

                // Nodes2.0 + 旧渲染器兼容：同步widget隐藏状态
                const setWidgetHidden = (widget, hidden) => {
                    widget.hidden = hidden;
                    widget.options ??= {};
                    widget.options.hidden = hidden;
                    const frontendWidget = widget.widgetId
                        ? app.graph?.getWidget?.(widget.widgetId)
                        : undefined;
                    if (frontendWidget?.options) {
                        frontendWidget.options.hidden = hidden;
                    }
                };

                const updateWidgets = () => {
                    const add_tags = node.widgets.find(w => w.name === "add_tags")?.value;
                    const add_character_list = node.widgets.find(w => w.name === "add_character_list")?.value;
                    const character_count = parseInt(node.widgets.find(w => w.name === "character_count")?.value || 1);
                    const add_character_tags = node.widgets.find(w => w.name === "add_character_tags")?.value;
                    const add_character_descriptions = node.widgets.find(w => w.name === "add_character_descriptions")?.value;

                    for (const w of node.widgets) {
                        if (["add_tags", "add_character_list", "character_count", "add_character_tags", "add_character_descriptions"].includes(w.name)) {
                            continue;
                        }

                        let show = true;

                        if (w.name === "tags") show = add_tags;
                        else if (w.name === "character_names") show = add_character_list;
                        else {
                            for (let i = 1; i <= 5; i++) {
                                if (w.name === `char${i}_name`) show = i <= character_count;
                                else if (w.name === `char${i}_tags`) show = i <= character_count && add_character_tags;
                                else if (w.name === `char${i}_description`) show = i <= character_count && add_character_descriptions;
                            }
                        }

                        // 只调用状态同步函数，不再修改type、computeSize、DOM元素
                        setWidgetHidden(w, !show);
                    }

                    setTimeout(() => {
                        const size = node.computeSize();
                        node.setSize([size[0], Math.max(size[1], 100)]);
                        app.graph.setDirtyCanvas(true, true);
                    }, 10);
                };

                // Attach callbacks to toggle widgets
                const toggleNames = [
                    "add_tags",
                    "add_character_list",
                    "character_count",
                    "add_character_tags",
                    "add_character_descriptions"
                ];

                for (const w of node.widgets) {
                    if (toggleNames.includes(w.name)) {
                        const originalCallback = w.callback;
                        w.callback = function () {
                            const ret = originalCallback ? originalCallback.apply(this, arguments) : undefined;
                            updateWidgets();
                            return ret;
                        };
                    }
                }

                const onAdded = node.onAdded;
                node.onAdded = function () {
                    if (onAdded) onAdded.apply(this, arguments);
                    updateWidgets();
                };

                const onConfigure = node.onConfigure;
                node.onConfigure = function () {
                    if (onConfigure) onConfigure.apply(this, arguments);
                    updateWidgets();
                };

                // Initial updates
                setTimeout(updateWidgets, 50);
                setTimeout(updateWidgets, 200);
            };
        }
    }
});
