# Dify 知识库同步服务需求拆解 (给后端同事)

## 1. 背景与目标
目前业务通过现有的“FAQ 配置页面”管理知识库，但该页面尚未与 Dify 大模型平台打通。
**目标**：实现业务在配置页面进行“增删改”操作并保存时，数据能实时（或近实时）同步到 Dify 知识库，避免人工手动入库。

## 2. 核心逻辑
后端服务需在“保存”逻辑中嵌入对 Dify API 的调用。

### A. 映射关系维护
在本地数据库（MySQL 等）中，FAQ 条目需关联 Dify 的 `document_id`。
- `faq_id` (本地) <-> `dify_document_id` (Dify)

### B. 操作场景
1. **新增 (Create)**:
   - 调用 Dify [通过文本创建文档 API](https://docs.dify.ai/v/zh-hans/guides/knowledge-base/api#1.-tong-guo-wen-ben-chuang-jian-wen-dang)。
   - 得到 `document_id` 后存入本地 DB。
2. **修改 (Update)**:
   - 根据本地存的 `dify_document_id`，调用 Dify [通过文本更新文档 API](https://docs.dify.ai/v/zh-hans/guides/knowledge-base/api#2.-tong-guo-wen-ben-geng-xin-wen-dang)。
3. **删除 (Delete)**:
   - 根据本地存的 `dify_document_id`，调用 Dify [删除文档 API](https://docs.dify.ai/v/zh-hans/guides/knowledge-base/api#3.-shan-chu-wen-dang)。

## 3. 简明任务列表
- [ ] **接口对接**：根据 [Dify 知识库 API 文档](https://docs.dify.ai/v/zh-hans/guides/knowledge-base/api) 封装工具类。
- [ ] **DB 变更**：在 FAQ 表中新增 `dify_document_id` 字段（String/Varchar 类型）。
- [ ] **钩子触发**：在原有的 `save/update/delete` 接口逻辑后增加异步调用（建议异步，避免阻塞业务保存）。
- [ ] **错误处理**：若 Dify API 调用失败，需记录日志或加入简单的重试机制。

## 4. Dify API 关键信息
- **Base URL**: `https://api.dify.ai/v1` (或私有部署地址)
- **Authentication**: Bearer Token (从 Dify 知识库设置页面获取的 API KEY)
- **Dataset ID**: 指定要同步到的知识库 ID。
